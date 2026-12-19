#!/usr/bin/env python3
"""
BriLLM v5.0 UltraDeep — 完整版FP64训练脚本

严格按照文档规范:
- 128层静态深度 (1 Prelude + 127 Talker)
- T ≤ 128轮动态循环
- 纯FP64精度
- BS=1 (强制)
- Gradient Checkpointing 每4层
- 目标内存: < 1TB ✅

用法:
    python train_v50_fp64.py --workers 2 --max_loop 12
"""

import os, sys, time, argparse
from datetime import datetime
from tqdm import tqdm

os.environ['OMP_NUM_THREADS'] = '8'
os.environ['MKL_NUM_THREADS'] = '8'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
import torch.multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def collate_fn(batch):
    """OmniDataset collate - 支持9通道输入"""
    ids_list, labs_list, al_list = [], [], []
    
    for item in batch:
        if not isinstance(item, (tuple, list)) or len(item) < 5:
            continue
        
        try:
            ids_list.append(item[0])      # (9,T)
            labs_list.append(item[1])      # (T,)
            al_list.append(item[2])       # (8,T)
        except Exception as e:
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


def train_worker(rank, world_size, args):
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = str(args.port)
    os.environ['LOCAL_RANK'] = str(rank)
    
    dist.init_process_group('gloo', rank=rank, world_size=world_size,
                           timeout=torch.distributed.default_pg_timeout)
    
    cores = 192 // world_size
    try:
        os.sched_setaffinity(0, range(rank*cores, (rank+1)*cores))
    except: pass
    
    device = torch.device('cpu')
    
    if rank == 0:
        log(f"\n{'='*80}")
        log(f" 🚀 BriLLM v5.0 UltraDeep COMPLETE VERSION (Pure FP64)")
        log(f"    Workers: {world_size} | BS={args.bs} | Loop≤{args.max_loop}")
        log(f"    Architecture: 128 layers + T≤128 loops")
        log(f"    Effective Depth: Up to 384!")
        log(f"    Precision: FP64 | Target Memory: < 1TB")
        log(f"{'='*80}\n")
    
    from dataset.cached_omni_dataset import CachedOmniDataset
    from transformers import AutoTokenizer
    
    tok = AutoTokenizer.from_pretrained('DATA_ROOT/minimind-o/minimind-o-master/model')
    ds = CachedOmniDataset(
        data_path=args.data_path, tokenizer=tok,
        cache_dir='DATA_ROOT/minimind-oDATA_ROOT/audio_cache', max_length=args.max_len
    )
    
    sampler = DistributedSampler(ds, world_size, rank, shuffle=True)
    loader = DataLoader(ds, batch_size=args.bs, num_workers=2, sampler=sampler,
                       collate_fn=collate_fn, pin_memory=False, drop_last=True)
    
    if rank == 0:
        log(f"Dataset: {len(ds)} samples | Batches/worker: {len(loader)}")
    
    # ★ Load v5.0 Complete Model (FP64) ★
    from model.model_v50_fp64_complete import (
        MiniMindDSBriLLMOmniV50_UltraDeep, BriCTMV50Config_FP64
    )
    
    cfg = BriCTMV50Config_FP64(
        vocab_size=args.vocab,
        hidden_size=args.hidden,
        intermediate_size=args.intermediate,
        prelude_layers=1,
        talker_layers=127,  # ★ 128层! ★
        enable_adc_loop=True,
        max_loop_depth=args.max_loop,
        loop_hidden_size=args.loop_dim,
        audio_vocab_size=args.audio_vocab,
        use_gradient_checkpointing=True,  # 必须!
        checkpoint_every_n_layers=4,       # 每4层!
    )
    
    if rank == 0:
        log(f"\n🏗️ Building complete 128-layer model...")
        t0 = time.time()
    
    model = MiniMindDSBriLLMOmniV50_UltraDeep(cfg).to(device).double()  # FP64!
    
    if rank == 0:
        log(f"Model built in {time.time()-t0:.1f}s")
    
    model = DDP(model, device_ids=None, find_unused_parameters=True)
    
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, eps=1e-10, weight_decay=0.01)
    sched = get_cosine_schedule(opt, 1000, len(loader)*args.epochs*world_size//args.bs)
    
    if rank == 0:
        log(f"\n{'='*80}")
        log(" Starting Training...")
        log("=" * 80)
    
    step = 0
    t_start = time.time()
    
    for ep in range(args.epochs):
        if rank == 0:
            log(f"\n--- Epoch {ep+1}/{args.epochs} ---")
        
        sampler.set_epoch(ep)
        model.train()
        loss_sum, n = 0.0, 0
        
        pbar = tqdm(loader, desc=f"Ep{ep+1}", disable=(rank!=0))
        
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
                
                if step % args.log_every == 0 and rank == 0:
                    avg = loss_sum / n
                    
                    # Monitor memory!
                    try:
                        import psutil
                        mem_gb = psutil.Process(os.getpid()).memory_info().rss / 1024**3
                    except:
                        mem_gb = 0
                    
                    log(f"[v5.0-FP64-Complete] Ep:{ep+1}({step}) "
                       f"loss:{avg:.4f} text:{out['text_loss'].item():.4f} "
                       f"audio:{out['audio_loss'].item():.4f if out['audio_loss'] is not None else 0:.4f} "
                       f"loop:{out['meta'].get('actual_depth','?')} "
                       f"mem:{mem_gb:.1f}GB/{1024:.0f}GB "
                       f"lr:{opt.param_groups[0]['lr']:.6f}")
            
            except Exception as e:
                if rank == 0:
                    log(f"[ERROR] Step {bi}: {e}")
                    import traceback; traceback.print_exc()
                continue
        
        if n > 0 and rank == 0:
            log(f"\n✅ Epoch {ep+1}: Avg Loss = {loss_sum/n:.4f}")
    
    if rank == 0:
        log(f"\n{'='*80}")
        log(f" 🎉 Training Complete! Time: {(time.time()-t_start)/3600:.1f}h")
        log("=" * 80)
    
    dist.destroy_process_group()


def get_cosine_schedule(optimizer, warmup_steps, total_steps):
    def fn(current_step):
        if current_step < warmup_steps:
            return float(current_step) / max(1, warmup_steps)
        progress = float(current_step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.1, 0.5 * (1 + math.cos(math.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', default='DATA_ROOT/minimind-o/dataset/sft_a2a.parquet')
    parser.add_argument('--max_len', type=int, default=350)
    parser.add_argument('--vocab', type=int, default=6400)
    parser.add_argument('--hidden', type=int, default=896)
    parser.add_argument('--intermediate', type=int, default=4864)
    parser.add_argument('--audio_vocab', type=int, default=1025)
    parser.add_argument('--loop_dim', type=int, default=512)
    parser.add_argument('--max_loop', type=int, default=12)
    parser.add_argument('--bs', type=int, default=1)  # FP64强制BS=1!
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--log_every', type=int, default=5)
    parser.add_argument('--port', type=int, default=12370)
    
    args = parser.parse_args()
    W = args.workers
    
    print(f"\n{'='*80}")
    print(f" BriLLM v5.0 ULTRADEEP COMPLETE (Pure FP64)")
    print(f"   Precision: FP64 | BS=1 | Checkpoint@4layers")
    print(f"   Workers: {W} | Max Loop: {args.max_loop}")
    print(f"   Total Static Layers: 128 (1+127)")
    print(f"{'='*80}\n")
    
    mp.spawn(train_worker, args=(W, args), nprocs=W, join=True)
