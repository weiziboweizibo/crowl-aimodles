"""
CTM v4.1 Light版本 - 多进程分布式CPU训练 (DDP)
利用192核CPU实现真正的并行训练

特性:
- torch.distributed (DDP) 多进程数据并行
- 8-16个worker进程，每个绑定不同CPU核心组
- 绕过Python GIL限制，真正利用多核
- 数据预加载到1TB RAM
- 预期速度提升: 4-8x vs 单进程

用法:
    python train_sft_ctm_bri_llm_omni_v41_light_ddp.py --num_workers 16 --device cpu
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

from transformers import AutoTokenizer  # 添加此行

os.environ['DS_SKIP_CUDA_CHECK'] = '1'
os.environ['DEEPSPEED_ADM_ALLOW_CUDA_MISMATCH'] = '1'
os.environ['TORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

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
        pass
    
    def get_utilization(self):
        try:
            result = os.popen("top -bn1 | grep '%Cpu' | head -1 | awk '{print $2}'").read()
            return float(result.strip()) if result.strip() else 0.0
        except:
            return 0.0


def log_model_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    Logger(f"   Total params: {total/1e6:.2f}M")
    Logger(f"   Trainable: {trainable/1e6:.2f}M")


def setup_distributed(rank, world_size):
    """初始化分布式训练环境"""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    
    dist.init_process_group(
        backend='gloo',  # CPU使用gloo后端
        rank=rank,
        world_size=world_size
    )
    
    Logger(f"[Rank {rank}] Distributed process group initialized")
    Logger(f"[Rank {rank}] World size: {world_size}")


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


class MemoryPreloadedDataset(Dataset):
    """内存预加载数据集类 - 并行版本"""
    def __init__(self, original_dataset, num_threads=48):
        self.data = [None] * len(original_dataset)  # 预分配列表
        self.max_length = original_dataset.max_length if hasattr(original_dataset, 'max_length') else 352
        Logger(f"   Loading {len(original_dataset)} samples to RAM using {num_threads} parallel threads...")
        
        from concurrent.futures import ThreadPoolExecutor, as_completed
        import threading
        
        def load_single_sample(idx):
            try:
                sample = original_dataset[idx]
                return (idx, sample)
            except Exception as e:
                return (idx, None)
        
        # 并行加载
        start_time = time.time()
        completed = 0
        
        with ThreadPoolExecutor(max_workers=num_threads) as executor:
            futures = {executor.submit(load_single_sample, idx): idx for idx in range(len(original_dataset))}
            
            for future in as_completed(futures):
                idx, sample = future.result()
                if sample is not None:
                    self.data[idx] = sample
                
                completed += 1
                if completed % 20000 == 0:
                    elapsed = time.time() - start_time
                    speed = completed / elapsed / 60  # samples/min
                    eta = (len(original_dataset) - completed) / speed / 60  # hours
                    Logger(f"   Progress: {completed}/{len(original_dataset)} ({100*completed/len(original_dataset):.1f}%) - Speed: {speed:.0f} samples/min - ETA: {eta:.1f}h")
        
        # 过滤None值
        self.data = [x for x in self.data if x is not None]
        
        preload_duration = time.time() - start_time
        Logger(f"   ✅ Loaded {len(self.data)} samples to RAM in {preload_duration:.1f}s ({preload_duration/60:.1f} min)")
        Logger(f"   Estimated memory: ~{len(self.data) * 50 / 1024:.1f} GB")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]


def train_worker(rank, world_size, args):
    """单个训练worker进程"""
    
    # 在函数内部导入（多进程spawn需要）
    from transformers import AutoTokenizer
    
    # 初始化分布式环境
    setup_distributed(rank, world_size)
    
    # 设置CPU亲和性（每个worker绑定不同的CPU核心）
    if args.device == 'cpu':
        cores_per_worker = 192 // world_size  # 192核 / worker数
        start_core = rank * cores_per_worker
        end_core = start_core + cores_per_worker - 1
        os.sched_setaffinity(0, range(start_core, end_core + 1))
        Logger(f"[Rank {rank}] Bound to CPU cores: {start_core}-{end_core} ({cores_per_worker} cores)")
    
    # 设置设备
    device = torch.device(args.device)
    
    # 只在rank 0打印日志
    def log_rank0(msg):
        if rank == 0:
            Logger(msg)
    
    log_rank0("=" * 70)
    log_rank0("🚀 CTM v4.1 Light - Multi-Process Distributed Training (DDP)")
    log_rank0(f"   Rank: {rank}/{world_size-1}")
    log_rank0(f"   Device: {device}")
    log_rank0(f"   Batch size: {args.batch_size} × {args.accumulation_steps} accum = {args.batch_size * args.accumulation_steps} eff")
    log_rank0(f"   Workers: {world_size}")
    log_rank0("=" * 70)
    
    # ===== 加载数据集 =====
    from dataset.cached_omni_dataset import CachedOmniDataset
    
    dataset_base = CachedOmniDataset(
        data_path=args.data_path,
        tokenizer=AutoTokenizer.from_pretrained("DATA_ROOT/minimind-o/minimind-o-master/model"),
        cache_dir=args.cache_dir,
        max_length=352,
    )
    
    # 预加载到内存（只在rank 0执行并广播）
    if args.preload_to_memory == 1:
        if rank == 0:
            log_rank0("\n🚀 Preloading ALL data to memory (1TB RAM available)...")
            start_preload = time.time()
            
        dataset = MemoryPreloadedDataset(dataset_base, num_threads=48)  # 48线程并行加载
        
        if rank == 0:
            preload_duration = time.time() - start_preload
            log_rank0(f"⚡ Preload completed in {preload_duration:.1f}s ({preload_duration/60:.1f} min)")
            log_rank0("📊 All data now in RAM - ZERO disk I/O during training!")
    else:
        dataset = dataset_base
    
    # ===== 创建DistributedSampler =====
    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=args.seed
    )
    
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=min(args.num_workers // world_size, 8),  # 每个worker分配部分workers
        pin_memory=False,  # CPU不需要pin_memory
        prefetch_factor=4,
        drop_last=False,
        collate_fn=collate_fn,
        persistent_workers=True,
    )
    
    log_rank0(f"DataLoader ready: {len(loader)} batches/worker (total ~{len(loader)*world_size})")
    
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
        sifu_num_layers=args.sifu_num_layers,
        shared_expert_n_layers=args.shared_expert_n_layers,
        overflow_threshold=args.overflow_threshold,
        overflow_re_routing=(args.overflow_rerouting == 1),
    )
    
    model = MiniMindDSBriLLMOmniV41(config).to(device)
    
    # 使用DDP包装模型
    model = DDP(model, device_ids=[rank] if args.device != 'cpu' else None)
    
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
            
            input_ids = batch['input_ids'].to(device)
            labels = batch['labels'].to(device)
            audio_labels = batch.get('audio_labels')
            audio_inputs = batch.get('audio_inputs')
            audio_lens = batch.get('audio_lens')
            
            if audio_labels is not None:
                audio_labels = audio_labels.to(device)
            if audio_inputs is not None:
                audio_inputs = audio_inputs.to(device)
            if audio_lens is not None:
                audio_lens = audio_lens.to(device)
            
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
                    
                    log_msg = f'[CTM-v4.1-Light-DDP] Epoch:[{epoch+1}/{args.epochs}]({global_step}), '
                    log_msg += f'loss: {avg_loss:.4f}, text: {avg_text:.4f}, audio: {avg_audio:.4f}, '
                    log_msg += f'lr: {current_lr:.6f}, cpu: {cpu_util:.1f}% (avg), '
                    log_msg += f'elapsed: {elapsed:.0f}min'
                    
                    Logger(log_msg)
                    
                    if progress_bar:
                        progress_bar.set_postfix({
                            'loss': f'{avg_loss:.4f}',
                            'lr': f'{current_lr:.6f}'
                        })
        
        # Epoch结束统计
        if rank == 0:
            avg_epoch_loss = epoch_loss_sum / max(epoch_steps, 1)
            log_rank0(f"\n✅ Epoch {epoch+1} completed! Avg Loss: {avg_epoch_loss:.4f}")
            
            if avg_epoch_loss < best_loss:
                best_loss = avg_epoch_loss
                save_path = args.output_dir + '/llm_light_ddp_best.pth'
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.module.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': best_loss,
                }, save_path)
                log_rank0(f"💾 Best model saved to {save_path}")
    
    # 清理
    cleanup_distributed()
    
    if rank == 0:
        total_time = (time.time() - epoch_start_time) / 3600  # hours
        log_rank0(f"\n🎉 Training completed! Total time: {total_time:.2f} hours")


def main():
    parser = argparse.ArgumentParser(description='CTM v4.1 Light DDP Training')
    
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
    parser.add_argument('--overflow_threshold', type=float, default=1.5)
    parser.add_argument('--overflow_rerouting', type=int, default=1)
    
    # 高级功能开关
    parser.add_argument('--enable_dual_stream', type=int, default=1)
    parser.add_argument('--enable_cmew', type=int, default=1)
    parser.add_argument('--sifu_num_layers', type=int, default=3)
    
    # ===== 分布式训练配置 =====
    parser.add_argument('--num_workers', type=int, default=16)        # DDP worker数 (推荐8-16, 最大化CPU利用)
    parser.add_argument('--device', type=str, default='cpu', choices=['cuda', 'cpu'])
    parser.add_argument('--master_port', type=int, default=12355)
    
    # ===== 训练超参 (DDP优化版 - 高CPU利用率) =====
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=8)           # 每个worker的batch size (小batch+多worker)
    parser.add_argument('--accumulation_steps', type=int, default=8)  # 梯度累积 (保持大effective batch)
    parser.add_argument('--learning_rate', type=float, default=2e-4)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--warmup_steps', type=int, default=100)
    parser.add_argument('--min_lr_ratio', type=float, default=0.1)
    
    # 数据配置
    parser.add_argument('--data_path', type=str, default='DATA_ROOT/minimind-o/dataset/sft_a2a.parquet')
    parser.add_argument('--output_dir', type=str, default='DATA_ROOT/minimind-o/out/light_ddp')
    parser.add_argument('--cache_dir', type=str, default='DATA_ROOT/minimind-o/audio_cache')
    parser.add_argument('--preload_to_memory', type=int, default=1)    # 全量预加载到RAM
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--log_every', type=int, default=10)           # 每10步日志
    
    # DataLoader配置
    parser.add_argument('--num_loader_workers', type=int, default=4)  # DataLoader workers per rank
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    Logger("=" * 70)
    Logger("🚀 Starting CTM v4.1 Light **DDP** Training")
    Logger(f"   Workers: {args.num_workers}")
    Logger(f"   Device: {args.device}")
    Logger(f"   Effective batch: {args.batch_size * args.num_workers * args.accumulation_steps}")
    Logger(f"   Preload to RAM: {'Yes' if args.preload_to_memory else 'No'}")
    Logger("=" * 70)
    
    # ===== PyTorch多线程优化 (利用全部CPU核心) =====
    num_threads = 12  # 每个PyTorch操作使用12个线程
    torch.set_num_threads(num_threads)
    torch.set_num_interop_threads(num_threads * 2)  # 线程间并行
    os.environ['OMP_NUM_THREADS'] = str(num_threads)
    os.environ['MKL_NUM_THREADS'] = str(num_threads)
    os.environ['OPENBLAS_NUM_THREADS'] = str(num_threads)
    os.environ['MKL_DYNAMIC'] = 'FALSE'  # 禁用MKL动态调整
    
    Logger(f"\n⚡ PyTorch线程优化:")
    Logger(f"   Intra-op threads: {torch.get_num_threads()}")
    Logger(f"   Inter-op threads: {torch.get_num_interop_threads()}")
    
    # 启动多进程训练
    world_size = args.num_workers
    
    Logger(f"\n🔥 Launching {world_size} distributed workers...")
    
    import torch.multiprocessing as mp
    mp.spawn(
        train_worker,
        args=(world_size, args),
        nprocs=world_size,
        join=True
    )
    
    Logger("\n✅ All workers finished!")


if __name__ == '__main__':
    main()
