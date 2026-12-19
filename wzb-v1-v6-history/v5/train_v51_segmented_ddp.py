#!/usr/bin/env python3
"""
BriLLM v5.1 Segmented Adaptive Loop — DDP训练脚本

特点:
- CPU FP32训练 (DDP加速)
- 多进程分布式数据并行
- 分段式自适应循环架构
- 8个Segment + 7个Pass-through + Final

用法:
    python -m torch.distributed.launch --nproc_per_node=NUM_GPUS train_v51_segmented_ddp.py --use_fake_data --epochs 20
"""

import os, sys, time, argparse, math
from datetime import datetime
from tqdm import tqdm
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

os.environ['CUDA_VISIBLE_DEVICES'] = ''

import torch
import torch.nn as nn


def setup_ddp():
    """初始化DDP环境"""
    rank = int(os.environ.get('RANK', 0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))

    if world_size > 1:
        dist.init_process_group(
            backend='gloo',
            init_method='env://',
            world_size=world_size,
            rank=rank
        )

    return rank, world_size, local_rank


def cleanup_ddp():
    """清理DDP环境"""
    if dist.is_initialized():
        dist.destroy_process_group()


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


class FakeDataset(torch.utils.data.Dataset):
    def __init__(self, vocab_size, max_len, num_samples=1000, audio_vocab_size=1025):
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.num_samples = num_samples
        self.audio_vocab_size = audio_vocab_size

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        input_ids = torch.randint(1, self.vocab_size, (9, self.max_len))
        labels = torch.randint(1, self.vocab_size, (self.max_len,))
        audio_labels = torch.randint(1, self.audio_vocab_size, (1, self.max_len))
        return input_ids, labels, audio_labels


def real_data_collate_fn(batch):
    ids_list = [item[0] for item in batch]
    labs_list = [item[1] for item in batch]
    al_list = [item[2] for item in batch]
    B = len(ids_list)
    max_S = max(x.size(-1) for x in ids_list)

    p_ids = torch.zeros(B, 9, max_S, dtype=torch.long)
    p_labs = torch.zeros(B, max_S, dtype=torch.long)
    p_al = torch.zeros(B, 8, max_S, dtype=torch.long)

    for i in range(B):
        S = min(ids_list[i].size(-1), max_S)
        ch = min(ids_list[i].size(0), 9)
        p_ids[i, :ch, :S] = ids_list[i][:ch, :S]

        L = min(labs_list[i].size(-1), max_S)
        p_labs[i, :L] = labs_list[i][:L]

        if al_list[i] is not None:
            AL = min(al_list[i].size(-1), max_S)
            al_ch = min(al_list[i].size(0), 8)
            p_al[i, :al_ch, :AL] = al_list[i][:al_ch, :AL].clamp(0, 1024)

    return {'input_ids': p_ids, 'labels': p_labs, 'audio_labels': p_al}


def collate_fn(batch):
    ids_list, labs_list, al_list = [], [], []

    for item in batch:
        if not isinstance(item, (tuple, list)) or len(item) < 5:
            continue

        try:
            ids_list.append(item[0])
            labs_list.append(item[1])
            al_list.append(item[2])
        except:
            continue

    if not ids_list:
        return None

    B = len(ids_list)
    max_S = max(x.size(-1) for x in ids_list)

    p_ids = torch.zeros(B, 9, max_S, dtype=torch.long)
    p_labs = torch.zeros(B, max_S, dtype=torch.long)
    p_al = None

    has_audio = any(x is not None for x in al_list)
    if has_audio and al_list[0] is not None and al_list[0].dim() == 2:
        n_ch = al_list[0].size(0)
        p_al = torch.zeros(B, n_ch, max_S, dtype=torch.long)

    for i in range(B):
        S = min(ids_list[i].size(-1), max_S)
        ch = min(ids_list[i].size(0), 9)
        p_ids[i, :ch, :S] = ids_list[i][:ch, :S]

        L = min(labs_list[i].size(-1), max_S)
        p_labs[i, :L] = labs_list[i][:L]

        if p_al is not None and al_list[i] is not None:
            AL = min(al_list[i].size(-1), max_S)
            NC = min(al_list[i].size(0), n_ch)
            p_al[i, :NC, :AL] = al_list[i][:NC, :AL]

    d = {'input_ids': p_ids, 'labels': p_labs}
    if has_audio:
        d['audio_labels'] = p_al

    return d


def get_cosine_schedule(optimizer, warmup_steps, total_steps):
    def fn(current_step):
        if current_step < warmup_steps:
            return float(current_step) / max(1, warmup_steps)
        progress = float(current_step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.1, 0.5 * (1 + math.cos(math.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)


def train(args, rank, world_size):
    device = torch.device('cpu')

    threads_per_process = 192 // world_size

    os.environ['OMP_NUM_THREADS'] = str(threads_per_process)
    os.environ['MKL_NUM_THREADS'] = str(threads_per_process)
    os.environ['NUMEXPR_NUM_THREADS'] = str(threads_per_process)
    os.environ['OPENBLAS_NUM_THREADS'] = str(threads_per_process)
    os.environ['OMP_PROC_BIND'] = 'close'
    os.environ['OMP_PLACES'] = 'cores'
    os.environ['MALLOC_CONF'] = 'numa_interleave:true'

    torch.set_num_threads(threads_per_process)
    torch.set_num_interop_threads(max(1, threads_per_process // 12))

    if rank == 0:
        log(f"\n{'='*80}")
        log(f" BriLLM v5.1 SEGMENTED ADAPTIVE LOOP")
        log(f"    Mode: CPU FP32 (DDP)")
        log(f"    World Size: {world_size} processes")
        log(f"    Threads per process: {threads_per_process}")
        log(f"    Precision: FP32")
        log(f"    Architecture: 8 Segments + 7 Pass-throughs + Final")
        log(f"    Segment T_max: [128, 32, 64, 32, 64, 32, 64, 128]")
        log(f"{'='*80}\n")

    if args.use_fake_data:
        ds = FakeDataset(vocab_size=args.vocab, max_len=args.max_len, num_samples=1000)
        collate_fn_used = simple_collate_fn
    else:
        from dataset.cached_omni_dataset import CachedOmniDataset
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained('./model')
        ds = CachedOmniDataset(
            data_path=args.data_path, tokenizer=tok,
            cache_dir='./dataset/audio_cache', max_length=args.max_len
        )
        collate_fn_used = real_data_collate_fn

    sampler = torch.utils.data.distributed.DistributedSampler(
        ds,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        drop_last=True
    )

    loader = torch.utils.data.DataLoader(
        ds, batch_size=args.bs, num_workers=args.num_workers,
        collate_fn=collate_fn_used, pin_memory=False, drop_last=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=2 if args.num_workers > 0 else None,
        sampler=sampler
    )

    if rank == 0:
        log(f"Dataset: {len(ds)} samples | Batches: {len(loader)}")

    from model.model_v51_segmented import (
        MiniMindDSBriLLMOmniV51_SegmentedLoop, BriCTMV51Config
    )

    cfg = BriCTMV51Config(
        vocab_size=args.vocab,
        hidden_size=args.hidden,
        intermediate_size=args.intermediate,
        audio_vocab_size=args.audio_vocab,
        enable_segmented_loop=True,
        enable_global_coordinator=False,
    )

    if rank == 0:
        log(f"\nBuilding v5.1 Segmented Model (FULL CONFIG)...")
        log(f"    hidden_size={args.hidden}, intermediate_size={args.intermediate}")
    t0 = time.time()

    model = MiniMindDSBriLLMOmniV51_SegmentedLoop(cfg).to(device)

    if world_size > 1:
        model = DDP(model, device_ids=None, output_device=None)

    if rank == 0:
        log(f"Model built in {time.time()-t0:.1f}s")

    params = sum(p.numel() for p in model.parameters())
    if rank == 0:
        log(f"Total parameters: {params/1e9:.2f}B")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, eps=1e-8, weight_decay=0.01)
    sched = get_cosine_schedule(opt, 1000, len(loader)*args.epochs//args.bs)

    if rank == 0:
        log(f"\n{'='*80}")
        log(" Starting Training...")
        log("=" * 80)

    step = 0
    t_start = time.time()

    for ep in range(args.epochs):
        sampler.set_epoch(ep)
        
        if rank == 0:
            log(f"\n--- Epoch {ep+1}/{args.epochs} ---")

        model.train()
        loss_sum, n = 0.0, 0

        if rank == 0:
            pbar = tqdm(loader, desc=f"Ep{ep+1}")
        else:
            pbar = loader

        for bi, batch in enumerate(pbar):
            if batch is None:
                continue

            try:
                ids = batch['input_ids'].to(device)
                labs = batch['labels'].to(device)
                alabs = batch.get('audio_labels')
                if alabs is not None:
                    alabs = alabs.to(device)

                out = model(ids, labels=labs, audio_labels=alabs)

                loss = out['loss']
                if loss is None:
                    continue

                opt.zero_grad()
                loss.backward()

                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()
                sched.step()

                loss_sum += loss.item()
                n += 1
                step += 1

                if rank == 0 and step % args.log_every == 0:
                    avg = loss_sum / n

                    try:
                        import psutil
                        mem_gb = psutil.Process(os.getpid()).memory_info().rss / 1024**3
                    except:
                        mem_gb = 0

                    total_loops = out['meta']['total_actual_loops']
                    max_loops = out['meta']['total_max_loops']

                    seg_info = []
                    for key, val in out['meta'].items():
                        if key.startswith('Segment_'):
                            seg_info.append(f"{key[-1]}:{val['actual_T']}")

                    audio_loss_str = f"{out['audio_loss'].item():.4f}" if out['audio_loss'] is not None else "0.0000"
                    log(f"[v5.1-Seg-DDP] Ep:{ep+1}({step}) "
                       f"loss:{avg:.4f} "
                       f"text:{out['text_loss'].item():.4f} "
                       f"audio:{audio_loss_str} "
                       f"loops:{total_loops}/{max_loops} "
                       f"[{' '.join(seg_info)}] "
                       f"mem:{mem_gb:.1f}GB")

            except Exception as e:
                if rank == 0:
                    log(f"[ERROR] Step {bi}: {e}")
                    import traceback
                    traceback.print_exc()
                continue

        if rank == 0 and n > 0:
            log(f"\nEpoch {ep+1}: Avg Loss = {loss_sum/n:.4f}")

    if rank == 0:
        log(f"\n{'='*80}")
        log(f" Training Complete! Time: {(time.time()-t_start)/3600:.1f}h")
        log("=" * 80)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', default='./dataset/sft_a2a_mini.parquet')
    parser.add_argument('--use_fake_data', action='store_true', help='Use fake dataset instead of real data')
    parser.add_argument('--max_len', type=int, default=350)
    parser.add_argument('--vocab', type=int, default=6400)
    parser.add_argument('--hidden', type=int, default=896)
    parser.add_argument('--intermediate', type=int, default=4864)
    parser.add_argument('--audio_vocab', type=int, default=1025)
    parser.add_argument('--bs', type=int, default=2)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--log_every', type=int, default=5)
    parser.add_argument('--local_rank', type=int, default=-1, help='Local rank for distributed training')
    parser.add_argument('--local-rank', type=int, default=-1, help='Local rank for distributed training (torchrun)')

    args = parser.parse_args()

    rank, world_size, local_rank = setup_ddp()

    print(f"\n{'='*80}")
    print(f" BriLLM v5.1 SEGMENTED ADAPTIVE LOOP - DDP")
    print(f"   Mode: CPU FP32 | BS={args.bs} | Workers={args.num_workers}")
    print(f"   World Size: {world_size} | Rank: {rank}")
    print(f"   Precision: FP32")
    print(f"   Architecture: 8 Segments + 7 Pass-throughs + Final")
    print(f"   Config: hidden={args.hidden}, intermediate={args.intermediate}")
    print(f"   Data: {'FAKE' if args.use_fake_data else 'REAL'}")
    print(f"{'='*80}\n")

    try:
        train(args, rank, world_size)
    finally:
        cleanup_ddp()
