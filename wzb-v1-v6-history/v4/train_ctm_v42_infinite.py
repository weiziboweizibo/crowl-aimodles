#!/usr/bin/env python3
"""
Bri CTM PI A2A MOE-L v4.2-Infinite — CPU DDP训练脚本
目标: 内存 < 768GB, 训练 ~3.05B 参数无限上下文模型

配置:
- 10 DDP workers (~60GB/worker, 总计 ~600GB)
- batch_size=2/worker, accum=16, eff_bs=320
- RoPE + GatedCumsum + 16 Experts MoE

用法:
    python train_ctm_v42_infinite.py --num_workers 10 --batch_size 2
"""

import os
import sys

os.environ['OMP_NUM_THREADS'] = '8'
os.environ['MKL_NUM_THREADS'] = '8'
os.environ['OPENBLAS_NUM_THREADS'] = '8'
os.environ['MKL_DYNAMIC'] = 'FALSE'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import time
import argparse
from datetime import datetime
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def Logger(msg):
    ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print(f"[{ts}] {msg}", flush=True)


class CPUMonitor:
    def __init__(self):
        self.samples = []
    
    def get_utilization(self):
        try:
            result = os.popen("top -bn1 | grep '%Cpu' | head -1 | awk '{print $2}'").read()
            util = float(result.strip()) if result.strip() else 0.0
            self.samples.append(util)
            if len(self.samples) > 10:
                self.samples.pop(0)
            return sum(self.samples) / len(self.samples)
        except:
            return 0.0


def log_model_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    Logger(f"   Total params: {total/1e6:.2f}M ({total/1e9:.2f}B)")
    Logger(f"   Trainable: {trainable/1e6:.2f}M")


def setup_distributed(rank, world_size, port=12357):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = str(port)
    
    dist.init_process_group(
        backend='gloo',
        rank=rank,
        world_size=world_size,
        timeout=torch.distributed.default_pg_timeout
    )


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def collate_fn(batch):
    """
    处理OmniDataset返回的tuple格式:
    return input_ids(9,T), text_labels(T), audio_labels(8,T), 
           audio_inputs(1,1,560), audio_len(int), pixel_values, spk_emb(192)
    """
    input_ids_list = []
    labels_list = []
    audio_labels_list = []
    audio_inputs_list = []
    audio_lens_list = []

    for item in batch:
        if item is None:
            continue
        
        try:
            # 支持tuple格式 (OmniDataset返回)
            if isinstance(item, (tuple, list)):
                if len(item) >= 5:
                    input_ids_list.append(item[0])      # (9, T) tensor
                    labels_list.append(item[1])          # (T,) text labels
                    audio_labels_list.append(item[2])   # (8, T) audio labels
                    audio_inputs_list.append(item[3])   # (1, 1, 560) or None
                    audio_lens_list.append(item[4])     # int
                else:
                    continue
            # 支持dict格式
            elif isinstance(item, dict):
                input_ids_list.append(item['input_ids'])
                labels_list.append(item.get('labels', item.get('text_labels')))
                
                al = item.get('audio_labels')
                audio_labels_list.append(al if al is not None else None)
                
                ai = item.get('audio_inputs')
                alen = item.get('audio_lens')
                audio_inputs_list.append(ai if ai is not None else None)
                audio_lens_list.append(alen if alen is not None else None)
            else:
                continue
                
        except Exception as e:
            print(f"[WARNING] collate_fn error: {e}")
            continue

    if len(input_ids_list) == 0:
        return None

    batch_size = len(input_ids_list)
    
    # 找到最大序列长度
    max_seq_len = max(x.size(-1) for x in input_ids_list)
    
    # 填充input_ids: (batch, 9, max_seq_len)
    padded_input_ids = torch.zeros(batch_size, 9, max_seq_len, dtype=torch.long)
    
    # 填充labels: (batch, max_seq_len)
    padded_labels = torch.zeros(batch_size, max_seq_len, dtype=torch.long)
    
    # 检查是否有有效音频数据 (检查audio_inputs或audio_labels)
    has_audio = (any(x is not None for x in audio_inputs_list) or 
                 any(x is not None for x in audio_labels_list))
    padded_audio_labels = None
    padded_audio_inputs = None
    padded_audio_lens = None
    
    if has_audio:
        # audio_labels: (8, T) → (batch, 8, max_seq_len)
        first_audio_labels = audio_labels_list[0]
        if first_audio_labels is not None and first_audio_labels.dim() == 2:
            n_audio_layers = first_audio_labels.size(0)  # 应该是8
            padded_audio_labels = torch.zeros(batch_size, n_audio_layers, max_seq_len, dtype=torch.long)
        
        # 找最大audio长度
        valid_audio_inputs = [x for x in audio_inputs_list if x is not None]
        if valid_audio_inputs:
            max_audio_len = max(x.size(-1) for x in valid_audio_inputs)
            padded_audio_inputs = torch.zeros(batch_size, 9, max_audio_len, dtype=torch.float)
            padded_audio_lens = torch.zeros(batch_size, dtype=torch.long)
    
    # 填充每个样本
    for i in range(batch_size):
        seq_len = input_ids_list[i].size(-1)
        
        # input_ids: (9, T) → pad to (9, max_seq_len)
        if input_ids_list[i].dim() == 2:
            padded_input_ids[i, :, :seq_len] = input_ids_list[i]
        else:
            padded_input_ids[i, :seq_len] = input_ids_list[i]
        
        # labels: (T,) → pad to (max_seq_len)
        label_len = min(labels_list[i].size(-1), max_seq_len)
        padded_labels[i, :label_len] = labels_list[i][:label_len]
        
        # audio_labels: (8, T) → pad to (8, max_seq_len)
        if audio_labels_list[i] is not None and padded_audio_labels is not None:
            audio_label_len = min(audio_labels_list[i].size(-1), max_seq_len)
            if audio_labels_list[i].dim() == 2:
                n_layers = min(audio_labels_list[i].size(0), padded_audio_labels.size(1))
                padded_audio_labels[i, :n_layers, :audio_label_len] = audio_labels_list[i][:n_layers, :audio_label_len]
        
        # audio_inputs: (1, 1, 560) or (9, T)
        if audio_inputs_list[i] is not None and padded_audio_inputs is not None:
            audio_input = audio_inputs_list[i]
            if audio_input.dim() >= 2:
                audio_len = audio_input.size(-1)
                if audio_input.dim() == 3:
                    # (1, 1, 560) 格式
                    channels = min(audio_input.size(0), 9)
                    padded_audio_inputs[i, :channels, :audio_len] = audio_input[:channels]
                elif audio_input.dim() == 2:
                    # (9, T) 格式
                    channels = min(audio_input.size(0), 9)
                    padded_audio_inputs[i, :channels, :audio_len] = audio_input[:channels]
                
                if audio_lens_list[i] is not None:
                    padded_audio_lens[i] = int(audio_lens_list[i])
                else:
                    padded_audio_lens[i] = audio_len

    batch_dict = {
        'input_ids': padded_input_ids,
        'labels': padded_labels,
    }
    
    if has_audio:
        batch_dict['audio_labels'] = padded_audio_labels
        batch_dict['audio_inputs'] = padded_audio_inputs
        batch_dict['audio_lens'] = padded_audio_lens
    
    return batch_dict


def train_worker(rank, world_size, args):
    """单个DDP worker进程"""
    
    from transformers import AutoTokenizer
    
    setup_distributed(rank, world_size, port=args.master_port)
    
    cores_per_worker = 192 // world_size
    start_core = rank * cores_per_worker
    end_core = min(start_core + cores_per_worker - 1, 191)
    
    try:
        os.sched_setaffinity(0, range(start_core, end_core + 1))
    except:
        pass
    
    intra_threads = min(args.intra_op_threads, cores_per_worker // 2)
    torch.set_num_threads(intra_threads)
    torch.set_num_interop_threads(max(2, intra_threads // 4))
    
    device = torch.device('cpu')
    
    def log_rank0(msg):
        if rank == 0:
            Logger(msg)
    
    if rank == 0:
        Logger("=" * 70)
        Logger("🚀 Bri CTM PI A2A MOE-L v4.2-Infinite — DDP Training")
        Logger(f"   Rank: {rank}/{world_size-1}")
        Logger(f"   Cores: {start_core}-{end_core} ({cores_per_worker} cores/worker)")
        Logger(f"   Batch: {args.batch_size} × {args.accumulation_steps} accum")
        Logger(f"   Effective BS: {args.batch_size * world_size * args.accumulation_steps}")
        Logger(f"   Model: H={args.hidden_size}, D={args.sifu_hidden_size}")
        Logger(f"   Layers: T={args.num_thinker_layers}/Ta={args.num_talker_layers}")
        Logger(f"   Experts: {args.num_experts}, k={args.num_experts_per_tok}")
        Logger("=" * 70)
    
    from dataset.cached_omni_dataset import CachedOmniDataset
    from model.model_v42_infinite import BriCTMPIA2AMoEConfigV42_Infinite, MiniMindDSBriLLMOmniV42_Infinite
    
    dataset = CachedOmniDataset(
        data_path=args.data_path,
        tokenizer=AutoTokenizer.from_pretrained("DATA_ROOT/minimind-o/minimind-o-master/model"),
        cache_dir=args.cache_dir,
        max_length=args.max_seq_len,
    )
    
    if rank == 0:
        log_rank0(f"Dataset loaded: {len(dataset)} samples")
    
    sampler = DistributedSampler(
        dataset, num_replicas=world_size, rank=rank,
        shuffle=True, seed=args.seed, drop_last=False)
    
    loader = DataLoader(
        dataset, batch_size=args.batch_size, sampler=sampler,
        num_workers=min(args.num_loader_workers, 4),
        pin_memory=False, prefetch_factor=min(args.prefetch_factor, 2),
        drop_last=False, collate_fn=collate_fn,
        persistent_workers=True, timeout=30)
    
    if rank == 0:
        log_rank0(f"DataLoader ready: {len(loader)} batches/worker × {world_size} workers")
    
    config = BriCTMPIA2AMoEConfigV42_Infinite(
        hidden_size=args.hidden_size,
        sifu_hidden_size=args.sifu_hidden_size,
        num_hidden_layers=args.num_thinker_layers,
        num_talker_hidden_layers=args.num_talker_layers,
        intermediate_size=args.intermediate_size,
        vocab_size=args.vocab_size,
        rope_base=args.rope_base,
        num_experts=args.num_experts,
        num_experts_per_tok=args.num_experts_per_tok,
        capacity_factor=args.capacity_factor,
        enable_overflow_reroute=(args.enable_reroute == 1),
        enable_dual_stream=(args.enable_dual_stream == 1),
        enable_cmew=(args.enable_cmew == 1),
    )
    
    if rank == 0:
        log_rank0("\n🏗️ Building v4.2-Infinite model...")
        start_build = time.time()
    
    model = MiniMindDSBriLLMOmniV42_Infinite(
        config,
        enable_dual_stream=(args.enable_dual_stream == 1),
        enable_cmew=(args.enable_cmew == 1)).to(device)
    
    if rank == 0:
        build_time = time.time() - start_build
        log_rank0(f"Model built in {build_time:.1f}s")
        log_model_params(model)
    
    model = DDP(model, device_ids=None, find_unused_parameters=True)
    
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=0.01)
    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=len(loader) * args.epochs * args.accumulation_steps,
        eta_min=args.learning_rate * args.min_lr_ratio)
    
    global_step = 0
    best_loss = float('inf')
    cpu_monitor = CPUMonitor()
    total_start_time = time.time()
    
    if rank == 0:
        log_rank0(f"\n{'='*60}\n Starting Training...\n{'='*60}")
    
    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        
        if rank == 0:
            log_rank0(f"\n{'='*60}\n Epoch {epoch+1}/{args.epochs}\n{'='*60}")
        
        epoch_loss_sum = 0.0
        epoch_text_loss_sum = 0.0
        epoch_audio_loss_sum = 0.0
        epoch_steps = 0
        
        model.train()
        
        progress_bar = tqdm(enumerate(loader), total=len(loader),
                           disable=(rank != 0), desc=f'Epoch {epoch+1}')
        
        for step_idx, batch in progress_bar:
            if batch is None:
                continue
            
            input_ids = batch['input_ids'].to(device, non_blocking=True)
            labels = batch['labels'].to(device, non_blocking=True)
            audio_labels = batch.get('audio_labels')
            audio_inputs = batch.get('audio_inputs')
            audio_lens = batch.get('audio_lens')
            
            if audio_labels is not None:
                audio_labels = audio_labels.to(device, non_blocking=True)
            if audio_inputs is not None:
                audio_inputs = audio_inputs.to(device, non_blocking=True)
            if audio_lens is not None:
                audio_lens = audio_lens.to(device, non_blocking=True)
            
            outputs = model(
                input_ids=input_ids,
                labels=labels,
                audio_labels=audio_labels,
                audio_inputs=audio_inputs,
                audio_lens=audio_lens,
                position_ids=None)
            
            loss = outputs['loss']
            text_loss = outputs.get('text_loss', loss)
            audio_loss = outputs.get('audio_loss', torch.tensor(0.0))
            
            # 调试: 首次打印实际loss值
            if rank == 0 and global_step == 0 and step_idx < 3:
                log_rank0(f"   [DEBUG] Step {step_idx}: loss={loss.item() if loss is not None else 'None'}, "
                         f"text_loss={text_loss.item() if isinstance(text_loss, torch.Tensor) else text_loss}, "
                         f"labels_range=[{labels.min().item()},{labels.max().item()}], "
                         f"ignore_count={(labels==-100).sum().item()}/{labels.numel()}")
            
            if loss is None or (isinstance(loss, torch.Tensor) and loss.item() == 0):
                if rank == 0 and step_idx < 5:
                    log_rank0(f"   [WARNING] Loss is zero/None at step {step_idx}! Checking model output...")
                    for k, v in outputs.items():
                        if isinstance(v, torch.Tensor):
                            log_rank0(f"      {k}: shape={v.shape}, mean={v.mean().item():.6f}")
            
            loss = loss / args.accumulation_steps
            loss.backward()
            
            if (step_idx + 1) % args.accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                
                global_step += 1
                
                epoch_loss_sum += loss.item() * args.accumulation_steps
                epoch_text_loss_sum += text_loss.item() if isinstance(text_loss, torch.Tensor) else 0
                epoch_audio_loss_sum += audio_loss.item() if isinstance(audio_loss, torch.Tensor) else 0
                epoch_steps += 1
                
                if rank == 0 and global_step % args.log_every == 0:
                    current_lr = optimizer.param_groups[0]['lr']
                    avg_loss = epoch_loss_sum / epoch_steps
                    avg_text = epoch_text_loss_sum / epoch_steps
                    avg_audio = epoch_audio_loss_sum / epoch_steps
                    
                    elapsed = (time.time() - total_start_time) / 60
                    cpu_util = cpu_monitor.get_utilization()
                    
                    log_msg = f'[v42-Infinite] Epoch:[{epoch+1}/{args.epochs}]({global_step}), '
                    log_msg += f'loss: {avg_loss:.4f}, text: {avg_text:.4f}, audio: {avg_audio:.4f}, '
                    log_msg += f'lr: {current_lr:.6f}, cpu: {cpu_util:.1f}%, elapsed: {elapsed:.0f}min'
                    
                    Logger(log_msg)
                    
                    progress_bar.set_postfix({
                        'loss': f'{avg_loss:.4f}',
                        'cpu': f'{cpu_util:.0f}%'})
        
        if rank == 0:
            avg_epoch_loss = epoch_loss_sum / max(epoch_steps, 1)
            log_rank0(f"\n✅ Epoch {epoch+1} completed! Avg Loss: {avg_epoch_loss:.4f}")
            
            if avg_epoch_loss < best_loss:
                best_loss = avg_epoch_loss
                save_path = os.path.join(args.output_dir, 'v42_infinite_best.pth')
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.module.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': best_loss,
                    'config': config.__dict__,
                }, save_path)
                log_rank0(f"💾 Best model saved to {save_path}")
    
    cleanup_distributed()
    
    if rank == 0:
        total_time = (time.time() - total_start_time) / 3600
        log_rank0(f"\n🎉 Training completed! Total time: {total_time:.2f} hours")


def main():
    parser = argparse.ArgumentParser(description="v4.2-Infinite DDP Training (<768GB RAM)")
    
    # v4.2-Infinite 核心架构参数
    parser.add_argument('--hidden_size', type=int, default=896)
    parser.add_argument('--sifu_hidden_size', type=int, default=128)
    parser.add_argument('--num_thinker_layers', type=int, default=12)
    parser.add_argument('--num_talker_layers', type=int, default=8)
    parser.add_argument('--intermediate_size', type=int, default=3584)
    parser.add_argument('--vocab_size', type=int, default=6400)
    parser.add_argument('--max_seq_len', type=int, default=352)
    
    # RoPE配置
    parser.add_argument('--rope_base', type=float, default=10000.0)
    
    # MoE配置
    parser.add_argument('--num_experts', type=int, default=16)
    parser.add_argument('--num_experts_per_tok', type=int, default=2)
    parser.add_argument('--capacity_factor', type=float, default=1.25)
    parser.add_argument('--enable_reroute', type=int, default=1)
    
    # 功能开关
    parser.add_argument('--enable_dual_stream', type=int, default=1)
    parser.add_argument('--enable_cmew', type=int, default=1)
    
    # DDP配置 (内存安全!)
    parser.add_argument('--num_workers', type=int, default=10)
    parser.add_argument('--master_port', type=int, default=12357)
    
    # 训练超参
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--accumulation_steps', type=int, default=16)
    parser.add_argument('--learning_rate', type=float, default=3e-5)
    parser.add_argument('--grad_clip', type=float, default=0.3)
    parser.add_argument('--warmup_steps', type=int, default=500)
    parser.add_argument('--min_lr_ratio', type=float, default=0.1)
    
    # 数据配置
    parser.add_argument('--data_path', type=str, default='DATA_ROOT/minimind-o/dataset/sft_a2a.parquet')
    parser.add_argument('--output_dir', type=str, default='DATA_ROOT/minimind-o/out/ctm_v42_infinite')
    parser.add_argument('--cache_dir', type=str, default='DATA_ROOT/minimind-o/audio_cache')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--log_every', type=int, default=5)
    parser.add_argument('--save_every', type=int, default=500)
    
    # DataLoader
    parser.add_argument('--num_loader_workers', type=int, default=2)
    parser.add_argument('--prefetch_factor', type=int, default=2)
    
    # 线程配置
    parser.add_argument('--intra_op_threads', type=int, default=8)
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    Logger("=" * 70)
    Logger("🚀 Bri CTM PI A2A MOE-L v4.2-Infinite — INFINITE CONTEXT MODEL")
    Logger(f"   Workers: {args.num_workers} (each ~60GB, total ~{args.num_workers*60}GB)")
    Logger(f"   Effective batch: {args.batch_size} × {args.num_workers} × {args.accumulation_steps} = {args.batch_size * args.num_workers * args.accumulation_steps}")
    Logger(f"   Position Encoding: RoPE (∞ positions)")
    Logger(f"   State Update: Gated Cumsum (O(1) decode)")
    Logger("=" * 70)
    
    world_size = args.num_workers
    
    Logger(f"\n🔥 Launching {world_size} DDP workers...")
    
    import torch.multiprocessing as mp
    mp.set_start_method('spawn', force=True)
    
    mp.spawn(train_worker, args=(world_size, args), nprocs=world_size, join=True)
    
    Logger("\n✅ All workers finished!")


if __name__ == '__main__':
    main()
