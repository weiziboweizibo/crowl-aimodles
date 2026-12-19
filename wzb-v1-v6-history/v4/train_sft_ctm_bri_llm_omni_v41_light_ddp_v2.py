"""
CTM v4.1 Light版本 - 超高CPU利用率分布式训练 (DDP)
目标: CPU利用率 ≥ 80% (192核服务器)

核心优化:
1. ❌ 移除预加载阶段 (瓶颈! 4 samples/min → 直接流式读取)
2. ✅ 48个DDP workers (每个绑定4核)
3. ✅ 每个worker 8个DataLoader workers (共384个数据加载线程)
4. ✅ OpenMP线程 = 4 (避免过度竞争，让更多workers并行)
5. ✅ 非阻塞I/O + 预取 (隐藏延迟)

用法:
    python train_sft_ctm_bri_llm_omni_v41_light_ddp_v2.py --num_workers 48 --device cpu
"""

import os
import sys
import time
import math
import json
import argparse
import logging
from datetime import datetime
from tqdm import tqdm

os.environ['DS_SKIP_CUDA_CHECK'] = '1'
os.environ['DEEPSPEED_ADM_ALLOW_CUDA_MISMATCH'] = '1'
os.environ['TORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

# ===== 关键：在导入torch前设置环境变量 =====
os.environ['OMP_NUM_THREADS'] = '4'      # 每个PyTorch操作4线程
os.environ['MKL_NUM_THREADS'] = '4'
os.environ['OPENBLAS_NUM_THREADS'] = '4'
os.environ['MKL_DYNAMIC'] = 'FALSE'

import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from torch.cuda.amp import autocast, GradScaler
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def Logger(msg):
    ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print(f"[{ts}] {msg}")
    sys.stdout.flush()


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
    Logger(f"   Total params: {total/1e6:.2f}M")
    Logger(f"   Trainable: {trainable/1e6:.2f}M")


def setup_distributed(rank, world_size, port=12355):
    """初始化分布式训练环境"""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = str(port)
    
    dist.init_process_group(
        backend='gloo',  # CPU使用gloo后端
        rank=rank,
        world_size=world_size,
        timeout=torch.distributed.default_pg_timeout
    )
    
    if rank == 0:
        Logger(f"[Rank {rank}] Distributed process group initialized (port={port})")


def cleanup_distributed():
    """清理分布式环境"""
    if dist.is_initialized():
        dist.destroy_process_group()


def collate_fn(batch):
    """自定义collate函数，处理None值和音频输入"""
    input_ids = []
    labels = []
    audio_labels_list = []
    audio_inputs_list = []
    audio_lens_list = []

    for item in batch:
        if item is None:
            continue
        
        try:
            input_ids.append(item['input_ids'])
            labels.append(item['labels'])
            
            if item.get('audio_labels') is not None:
                audio_labels_list.append(item['audio_labels'])
            else:
                audio_labels_list.append(None)

            if item.get('audio_inputs') is not None and item.get('audio_lens') is not None:
                audio_inputs_list.append(item['audio_inputs'])
                audio_lens_list.append(item['audio_lens'])
            else:
                audio_inputs_list.append(None)
                audio_lens_list.append(None)
        except Exception as e:
            continue

    if len(input_ids) == 0:
        return None

    max_len = max(x.size(0) for x in input_ids)
    
    padded_input_ids = torch.zeros(len(input_ids), max_len, dtype=torch.long)
    padded_labels = torch.zeros(len(input_ids), max_len, dtype=torch.long)
    
    has_audio = any(x is not None for x in audio_inputs_list)
    padded_audio_labels = None
    padded_audio_inputs = None
    padded_audio_lens = None
    
    if has_audio:
        padded_audio_labels = torch.zeros(len(input_ids), max_len, dtype=torch.float)
        
        all_audio_inputs = [x for x in audio_inputs_list if x is not None]
        if all_audio_inputs:
            max_audio_len = max(x.size(-1) for x in all_audio_inputs)
            padded_audio_inputs = torch.zeros(len(input_ids), 9, max_audio_len, dtype=torch.float)
            padded_audio_lens = torch.zeros(len(input_ids), dtype=torch.long)
    
    for i in range(len(input_ids)):
        seq_len = input_ids[i].size(0)
        padded_input_ids[i, :seq_len] = input_ids[i]
        padded_labels[i, :seq_len] = labels[i]
        
        if audio_labels_list[i] is not None:
            padded_audio_labels[i, :seq_len] = audio_labels_list[i]
        
        if audio_inputs_list[i] is not None and audio_lens_list[i] is not None:
            audio_len = audio_inputs_list[i].size(-1)
            padded_audio_inputs[i, :, :audio_len] = audio_inputs_list[i]
            padded_audio_lens[i] = audio_lens_list[i]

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
    """单个训练worker进程 - 高度优化的CPU版本"""
    
    # 在函数内部导入（多进程spawn需要）
    from transformers import AutoTokenizer
    
    # ===== 线程优化 (每个worker独立设置) =====
    num_intra_threads = 4   # PyTorch操作内并行
    num_inter_threads = 2   # PyTorch操作间并行
    
    torch.set_num_threads(num_intra_threads)
    torch.set_num_interop_threads(num_inter_threads)
    
    # 初始化分布式环境
    setup_distributed(rank, world_size, port=args.master_port)
    
    # 设置CPU亲和性（每个worker绑定不同的CPU核心）
    if args.device == 'cpu':
        cores_per_worker = 192 // world_size  # 192核 / worker数
        start_core = rank * cores_per_worker
        end_core = min(start_core + cores_per_worker - 1, 191)
        try:
            os.sched_setaffinity(0, range(start_core, end_core + 1))
            if rank == 0:
                Logger(f"[Rank {rank}] Bound to CPU cores: {start_core}-{end_core} ({cores_per_worker} cores/worker)")
        except Exception as e:
            if rank == 0:
                Logger(f"[Rank {rank}] Warning: Could not set CPU affinity: {e}")
    
    # 设置设备
    device = torch.device(args.device)
    
    # 只在rank 0打印日志
    def log_rank0(msg):
        if rank == 0:
            Logger(msg)
    
    log_rank0("=" * 70)
    log_rank0("🚀 CTM v4.1 Light v2 - ULTRA HIGH CPU UTILIZATION")
    log_rank0(f"   Rank: {rank}/{world_size-1}")
    log_rank0(f"   Device: {device}")
    log_rank0(f"   Batch size: {args.batch_size} × {args.accumulation_steps} accum = {args.batch_size * args.accumulation_steps} eff")
    log_rank0(f"   Workers: {world_size}")
    log_rank0(f"   Intra-op threads: {num_intra_threads}, Inter-op threads: {num_inter_threads}")
    log_rank0("=" * 70)
    
    # ===== 加载数据集 (直接使用CachedOmniDataset，不预加载!) =====
    from dataset.cached_omni_dataset import CachedOmniDataset
    
    dataset = CachedOmniDataset(
        data_path=args.data_path,
        tokenizer=AutoTokenizer.from_pretrained("DATA_ROOT/minimind-o/minimind-o-master/model"),
        cache_dir=args.cache_dir,
        max_length=352,
    )
    
    log_rank0(f"Dataset loaded: {len(dataset)} samples")
    
    # ===== 创建DistributedSampler (关键：让DataLoader处理数据加载) =====
    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=args.seed,
        drop_last=False
    )
    
    # 高性能DataLoader配置
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_loader_workers,          # 每个worker的数据加载线程数
        pin_memory=False,                              # CPU不需要
        prefetch_factor=args.prefetch_factor,         # 预取因子
        drop_last=False,
        collate_fn=collate_fn,
        persistent_workers=True,                       # 保持worker存活
        timeout=30,                                    # 数据加载超时
    )
    
    log_rank0(f"DataLoader ready: {len(loader)} batches/worker × {world_size} workers")
    
    # ===== 构建模型 =====
    from model.model_ctm_bri_llm_omni_v41 import BriLLMOmniConfigV41, MiniMindDSBriLLMOmniV41
    
    config = BriLLMOmniConfigV41(
        hidden_size=args.hidden_size,
        sifu_hidden_size=args.sifu_hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        num_talker_hidden_layers=args.num_talker_hidden_layers,
        intermediate_size=args.intermediate_size,
        use_moe=(args.use_moe == 1),
        num_experts=args.num_experts,
        num_experts_per_tok=args.num_experts_per_tok,
        vocab_size=args.vocab_size,
        max_position_embeddings=args.max_seq_len,
        enable_dual_stream=(args.enable_dual_stream == 1),
        enable_cmew=(args.enable_cmew == 1),
        audio_hidden_size=args.hidden_size,
        shared_expert_n_layers=args.shared_expert_n_layers,
        capacity_factor=args.capacity_factor,
        enable_overflow_reroute=(args.enable_reroute == 1),
    )
    
    model = MiniMindDSBriLLMOmniV41(config).to(device)
    
    # 使用DDP包装模型
    model = DDP(model, device_ids=None)  # CPU不需要device_ids
    
    if rank == 0:
        log_model_params(model.module)
    
    # ===== 优化器和学习率调度器 =====
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=0.01
    )
    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=len(loader) * args.epochs * args.accumulation_steps,
        eta_min=args.learning_rate * args.min_lr_ratio
    )
    
    # ===== 训练循环 =====
    global_step = 0
    best_loss = float('inf')
    cpu_monitor = CPUMonitor()
    epoch_start_time = time.time()
    
    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)  # 重要：每个epoch重新shuffle
        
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
            
            # Forward pass
            outputs = model(
                input_ids=input_ids,
                labels=labels,
                audio_labels=audio_labels,
                audio_inputs=audio_inputs,
                audio_lens=audio_lens,
                position_ids=None
            )
            
            loss = outputs['loss']
            text_loss = outputs.get('text_loss', loss)
            audio_loss = outputs.get('audio_loss', torch.tensor(0.0))
            
            # Backward pass
            loss = loss / args.accumulation_steps
            loss.backward()
            
            if (step_idx + 1) % args.accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                
                global_step += 1
                
                # 统计loss
                epoch_loss_sum += loss.item() * args.accumulation_steps
                epoch_text_loss_sum += text_loss.item()
                epoch_audio_loss_sum += audio_loss.item()
                epoch_steps += 1
                
                # 日志输出（只在一个进程）
                if rank == 0 and global_step % args.log_every == 0:
                    current_lr = optimizer.param_groups[0]['lr']
                    avg_loss = epoch_loss_sum / epoch_steps
                    avg_text = epoch_text_loss_sum / epoch_steps
                    avg_audio = epoch_audio_loss_sum / epoch_steps
                    
                    elapsed = (time.time() - epoch_start_time) / 60  # minutes
                    cpu_util = cpu_monitor.get_utilization()
                    
                    log_msg = f'[CTM-v4.1-Light-v2] Epoch:[{epoch+1}/{args.epochs}]({global_step}), '
                    log_msg += f'loss: {avg_loss:.4f}, text: {avg_text:.4f}, audio: {avg_audio:.4f}, '
                    log_msg += f'lr: {current_lr:.6f}, cpu: {cpu_util:.1f}% (avg), '
                    log_msg += f'elapsed: {elapsed:.0f}min'
                    
                    Logger(log_msg)
                    
                    if progress_bar:
                        progress_bar.set_postfix({
                            'loss': f'{avg_loss:.4f}',
                            'cpu': f'{cpu_util:.0f}%',
                            'lr': f'{current_lr:.6f}'
                        })
        
        # Epoch结束统计
        if rank == 0:
            avg_epoch_loss = epoch_loss_sum / max(epoch_steps, 1)
            log_rank0(f"\n✅ Epoch {epoch+1} completed! Avg Loss: {avg_epoch_loss:.4f}")
            
            if avg_epoch_loss < best_loss:
                best_loss = avg_epoch_loss
                save_path = os.path.join(args.output_dir, 'llm_light_v2_best.pth')
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.module.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': best_loss,
                    'config': config.__dict__,
                }, save_path)
                log_rank0(f"💾 Best model saved to {save_path}")
    
    # 清理
    cleanup_distributed()
    
    if rank == 0:
        total_time = (time.time() - epoch_start_time) / 3600  # hours
        log_rank0(f"\n🎉 Training completed! Total time: {total_time:.2f} hours")


def main():
    parser = argparse.ArgumentParser(description='CTM v4.1 Light DDP Training v2 - Ultra High CPU Utilization')
    
    # ===== Light版本核心配置 =====
    parser.add_argument('--hidden_size', type=int, default=256)
    parser.add_argument('--sifu_hidden_size', type=int, default=32)
    parser.add_argument('--num_hidden_layers', type=int, default=6)
    parser.add_argument('--num_talker_hidden_layers', type=int, default=3)
    parser.add_argument('--intermediate_size', type=int, default=1024)
    parser.add_argument('--vocab_size', type=int, default=6400)
    parser.add_argument('--max_seq_len', type=int, default=352)
    
    # MoE配置
    parser.add_argument('--use_moe', type=int, default=1)
    parser.add_argument('--num_experts', type=int, default=6)
    parser.add_argument('--num_experts_per_tok', type=int, default=2)
    parser.add_argument('--shared_expert_n_layers', type=int, default=1)
    parser.add_argument('--capacity_factor', type=float, default=1.25)
    parser.add_argument('--enable_reroute', type=int, default=1)
    
    # 高级功能开关
    parser.add_argument('--enable_dual_stream', type=int, default=1)
    parser.add_argument('--enable_cmew', type=int, default=1)
    
    # ===== 分布式训练配置 (v2优化版 - 内存安全) =====
    parser.add_argument('--num_workers', type=int, default=24)       # DDP worker数 (24 workers × 8核 = 192核, 避免内存爆!)
    parser.add_argument('--device', type=str, default='cpu', choices=['cuda', 'cpu'])
    parser.add_argument('--master_port', type=int, default=12355)
    
    # ===== 训练超参 (v2优化版 - 小batch多worker) =====
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=4)           # 每个worker的小batch (4×48=192 effective)
    parser.add_argument('--accumulation_steps', type=int, default=4)  # 梯度累积 (4×4=16 effective batch)
    parser.add_argument('--learning_rate', type=float, default=2e-4)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--warmup_steps', type=int, default=100)
    parser.add_argument('--min_lr_ratio', type=float, default=0.1)
    
    # 数据配置
    parser.add_argument('--data_path', type=str, default='DATA_ROOT/minimind-o/dataset/sft_a2a.parquet')
    parser.add_argument('--output_dir', type=str, default='DATA_ROOT/minimind-o/out/light_ddp_v2')
    parser.add_argument('--cache_dir', type=str, default='DATA_ROOT/minimind-o/audio_cache')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--log_every', type=int, default=20)           # 每20步日志
    
    # ===== DataLoader配置 (v2关键优化 - 内存安全) =====
    parser.add_argument('--num_loader_workers', type=int, default=4)   # 每个DDP worker的DataLoader workers (4×24=96 threads)
    parser.add_argument('--prefetch_factor', type=int, default=2)      # 预取因子 (降低内存占用)
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    Logger("=" * 70)
    Logger("🚀 CTM v4.1 Light v2 - ULTRA HIGH CPU UTILIZATION MODE")
    Logger(f"   Target: ≥80% CPU utilization on 192-core server")
    Logger(f"   Workers: {args.num_workers} (each binds ~{192//args.num_workers} cores)")
    Logger(f"   Effective batch size: {args.batch_size * args.num_workers * args.accumulation_steps}")
    Logger(f"   DataLoader workers: {args.num_loader_workers}/rank (total: {args.num_loader_workers * args.num_workers})")
    Logger(f"   OMP threads: {os.environ.get('OMP_NUM_THREADS', '4')}")
    Logger("=" * 70)
    
    # 启动多进程训练
    world_size = args.num_workers
    
    Logger(f"\n🔥 Launching {world_size} distributed workers...")
    Logger(f"   Expected CPU utilization: {(world_size * 4 / 192) * 100:.0f}%+ (theoretical)")
    
    import torch.multiprocessing as mp
    mp.set_start_method('spawn', force=True)
    
    mp.spawn(
        train_worker,
        args=(world_size, args),
        nprocs=world_size,
        join=True
    )
    
    Logger("\n✅ All workers finished!")


if __name__ == '__main__':
    main()
