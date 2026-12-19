#!/usr/bin/env python3
"""
Bri CTM PI A2A MOE v4.1 完整版 - DDP多进程CPU训练 (内存安全版)
目标: CPU利用率 ≥ 60% + 内存 < 512GB

配置:
- 12 DDP workers (每worker ~35GB, 总计 ~420GB)
- 每个worker绑定 192/12 = 16 核
- OMP_NUM_THREADS = 8 (每个操作8线程)
- batch_size = 4 per worker (effective = 48)

内存预算:
├── 模型参数: ~4GB/worker × 12 = 48GB
├── 优化器状态: ~16GB/worker × 12 = 192GB
├── DataLoader: ~3GB/worker × 12 = 36GB
└── 其他开销: ~5GB/worker × 12 = 60GB
总计: ~336GB < 512GB ✅

用法:
    python train_ctm_v41_full_ddp.py --num_workers 12 --batch_size 4
"""

import os
import sys

# ===== 环境变量设置 =====
os.environ['OMP_NUM_THREADS'] = '8'
os.environ['MKL_NUM_THREADS'] = '8'
os.environ['OPENBLAS_NUM_THREADS'] = '8'
os.environ['MKL_DYNAMIC'] = 'FALSE'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import time
import argparse
import math
from datetime import datetime
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
import numpy as np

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


def setup_distributed(rank, world_size, port=12355):
    """初始化分布式训练环境"""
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
    """自定义collate函数"""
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
    """单个DDP worker进程"""
    
    from transformers import AutoTokenizer
    
    # 初始化分布式环境
    setup_distributed(rank, world_size, port=args.master_port)
    
    # 设置CPU亲和性
    cores_per_worker = 192 // world_size
    start_core = rank * cores_per_worker
    end_core = min(start_core + cores_per_worker - 1, 191)
    
    try:
        os.sched_setaffinity(0, range(start_core, end_core + 1))
    except:
        pass
    
    # PyTorch线程配置
    intra_threads = min(args.intra_op_threads, cores_per_worker // 2)
    torch.set_num_threads(intra_threads)
    torch.set_num_interop_threads(max(2, intra_threads // 4))
    
    device = torch.device('cpu')
    
    def log_rank0(msg):
        if rank == 0:
            Logger(msg)
    
    log_rank0("=" * 70)
    log_rank0("🚀 Bri CTM PI A2A MOE v4.1 FULL - DDP Mode")
    log_rank0(f"   Rank: {rank}/{world_size-1}")
    log_rank0(f"   Cores: {start_core}-{end_core} ({cores_per_worker} cores)")
    log_rank0(f"   Threads: intra={torch.get_num_threads()}, inter={torch.get_num_interop_threads()}")
    log_rank0(f"   Batch size: {args.batch_size} × {args.accumulation_steps} accum")
    log_rank0("=" * 70)
    
    # 加载数据集
    from dataset.cached_omni_dataset import CachedOmniDataset
    
    dataset = CachedOmniDataset(
        data_path=args.data_path,
        tokenizer=AutoTokenizer.from_pretrained("DATA_ROOT/minimind-o/minimind-o-master/model"),
        cache_dir=args.cache_dir,
        max_length=args.max_seq_len,
    )
    
    if rank == 0:
        log_rank0(f"Dataset loaded: {len(dataset)} samples")
    
    # DistributedSampler
    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=args.seed,
        drop_last=False
    )
    
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=min(args.num_loader_workers, 4),
        pin_memory=False,
        prefetch_factor=min(args.prefetch_factor, 2),
        drop_last=False,
        collate_fn=collate_fn,
        persistent_workers=True,
        timeout=30,
    )
    
    if rank == 0:
        log_rank0(f"DataLoader ready: {len(loader)} batches/worker × {world_size} workers")
    
    # 构建模型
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
    
    # ===== TorchScript 编译 (提升CPU利用率!) =====
    if args.use_torchscript:
        log_rank0("\n🔥 Enabling TorchScript compilation for CPU acceleration...")
        start_compile = time.time()
        
        try:
            import torch.nn as nn
            
            class TorchScriptModelWrapper(nn.Module):
                """包装模型以支持TorchScript (将dict输出转为tuple)"""
                
                def __init__(self, inner_model):
                    super().__init__()
                    self.model = inner_model
                
                def forward(self, input_ids, labels):
                    outputs = self.model(input_ids=input_ids, labels=labels)
                    return (
                        outputs['loss'],
                        outputs.get('text_loss', outputs['loss']),
                        outputs.get('audio_loss', torch.tensor(0.0)),
                        outputs.get('aux_loss', torch.tensor(0.0)),
                        outputs.get('text_logits', None),
                    )
            
            # 包装模型
            wrapped_model = TorchScriptModelWrapper(model).to(device)
            wrapped_model.eval()
            
            # 创建示例输入
            example_input_ids = torch.randint(0, args.vocab_size, (2, args.max_seq_len), device=device)
            example_labels = torch.randint(0, args.vocab_size, (2, args.max_seq_len), device=device)
            
            # 使用trace编译wrapper
            with torch.no_grad():
                traced_model = torch.jit.trace(
                    wrapped_model,
                    (example_input_ids, example_labels),
                    check_trace=False
                )
            
            # 验证traced模型输出
            with torch.no_grad():
                test_output = traced_model(example_input_ids, example_labels)
                log_rank0(f"   ✅ Trace successful! Output: tuple({len(test_output)} items)")
            
            # 替换原始模型
            model = traced_model
            
            compile_time = time.time() - start_compile
            log_rank0(f"   ⚡ TorchScript compiled in {compile_time:.1f}s")
            
        except Exception as e:
            log_rank0(f"   ⚠️ TorchScript trace failed: {e}")
            log_rank0("   Falling back to eager mode")
        
        # 切回训练模式
        if hasattr(model, 'train'):
            model.train()
    
    model = DDP(model, device_ids=None)
    
    if rank == 0:
        log_model_params(model.module)
    
    # 优化器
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
    
    # 训练循环
    global_step = 0
    best_loss = float('inf')
    cpu_monitor = CPUMonitor()
    epoch_start_time = time.time()
    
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
                position_ids=None
            )
            
            # 兼容TorchScript (tuple) 和普通模式 (dict)
            if isinstance(outputs, tuple):
                loss, text_loss, audio_loss, aux_loss, text_logits = outputs
            else:
                loss = outputs['loss']
                text_loss = outputs.get('text_loss', loss)
                audio_loss = outputs.get('audio_loss', torch.tensor(0.0))
            
            loss = loss / args.accumulation_steps
            loss.backward()
            
            if (step_idx + 1) % args.accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                
                global_step += 1
                
                epoch_loss_sum += loss.item() * args.accumulation_steps
                epoch_text_loss_sum += text_loss.item()
                epoch_audio_loss_sum += audio_loss.item()
                epoch_steps += 1
                
                if rank == 0 and global_step % args.log_every == 0:
                    current_lr = optimizer.param_groups[0]['lr']
                    avg_loss = epoch_loss_sum / epoch_steps
                    avg_text = epoch_text_loss_sum / epoch_steps
                    avg_audio = epoch_audio_loss_sum / epoch_steps
                    
                    elapsed = (time.time() - epoch_start_time) / 60
                    cpu_util = cpu_monitor.get_utilization()
                    
                    log_msg = f'[CTM-v4.1-DDP] Epoch:[{epoch+1}/{args.epochs}]({global_step}), '
                    log_msg += f'loss: {avg_loss:.4f}, text: {avg_text:.4f}, audio: {avg_audio:.4f}, '
                    log_msg += f'lr: {current_lr:.6f}, cpu: {cpu_util:.1f}% (avg), '
                    log_msg += f'elapsed: {elapsed:.0f}min'
                    
                    Logger(log_msg)
                    
                    progress_bar.set_postfix({
                        'loss': f'{avg_loss:.4f}',
                        'cpu': f'{cpu_util:.0f}%',
                        'lr': f'{current_lr:.6f}'
                    })
        
        if rank == 0:
            avg_epoch_loss = epoch_loss_sum / max(epoch_steps, 1)
            log_rank0(f"\n✅ Epoch {epoch+1} completed! Avg Loss: {avg_epoch_loss:.4f}")
            
            if avg_epoch_loss < best_loss:
                best_loss = avg_epoch_loss
                save_path = os.path.join(args.output_dir, 'ctm_v41_ddp_best.pth')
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
        total_time = (time.time() - epoch_start_time) / 3600
        log_rank0(f"\n🎉 Training completed! Total time: {total_time:.2f} hours")


def main():
    parser = argparse.ArgumentParser(description="Bri CTM v4.1 Full DDP Training (<512GB RAM)")
    
    # 完整版v4.1架构参数
    parser.add_argument('--hidden_size', type=int, default=768)
    parser.add_argument('--sifu_hidden_size', type=int, default=96)
    parser.add_argument('--num_hidden_layers', type=int, default=10)
    parser.add_argument('--num_talker_hidden_layers', type=int, default=6)
    parser.add_argument('--intermediate_size', type=int, default=3072)
    parser.add_argument('--vocab_size', type=int, default=6400)
    parser.add_argument('--max_seq_len', type=int, default=352)
    
    # MoE配置
    parser.add_argument('--use_moe', type=int, default=1)
    parser.add_argument('--num_experts', type=int, default=12)
    parser.add_argument('--num_experts_per_tok', type=int, default=2)
    parser.add_argument('--shared_expert_n_layers', type=int, default=2)
    parser.add_argument('--capacity_factor', type=float, default=1.25)
    parser.add_argument('--enable_reroute', type=int, default=1)
    
    # 高级功能
    parser.add_argument('--enable_dual_stream', type=int, default=1)
    parser.add_argument('--enable_cmew', type=int, default=1)
    
    # DDP配置 (内存安全!)
    parser.add_argument('--num_workers', type=int, default=12)       # 12 workers × ~35GB = ~420GB < 512GB
    parser.add_argument('--master_port', type=int, default=12355)
    
    # 训练超参
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=4)           # 每个worker的batch
    parser.add_argument('--accumulation_steps', type=int, default=4)   # eff_bs = 4×12×4 = 192
    parser.add_argument('--learning_rate', type=float, default=5e-5)
    parser.add_argument('--grad_clip', type=float, default=0.5)
    parser.add_argument('--warmup_steps', type=int, default=500)
    parser.add_argument('--min_lr_ratio', type=float, default=0.1)
    
    # 数据配置
    parser.add_argument('--data_path', type=str, default='DATA_ROOT/minimind-o/dataset/sft_a2a.parquet')
    parser.add_argument('--output_dir', type=str, default='DATA_ROOT/minimind-o/out/ctm_v41_ddp')
    parser.add_argument('--cache_dir', type=str, default='DATA_ROOT/minimind-o/audio_cache')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--log_every', type=int, default=10)
    parser.add_argument('--save_steps', type=int, default=1000)
    
    # DataLoader配置 (降低内存!)
    parser.add_argument('--num_loader_workers', type=int, default=2)   # 每个worker 2个loader workers
    parser.add_argument('--prefetch_factor', type=int, default=2)
    
    # 线程配置
    parser.add_argument('--intra_op_threads', type=int, default=8)     # 每个PyTorch操作8线程
    
    # TorchScript编译
    parser.add_argument('--use_torchscript', type=int, default=1)      # 启用TorchScript编译加速
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    Logger("=" * 70)
    Logger("🚀 Bri CTM PI A2A MOE v4.1 FULL - DDP MODE (<768GB RAM)")
    Logger(f"   Workers: {args.num_workers} (each ~55GB, total ~{args.num_workers*55}GB)")
    Logger(f"   Effective batch: {args.batch_size} × {args.num_workers} × {args.accumulation_steps} = {args.batch_size * args.num_workers * args.accumulation_steps}")
    Logger(f"   Cores/worker: {192 // args.num_workers}")
    Logger(f"   OMP threads: {args.intra_op_threads}")
    Logger(f"   TorchScript: {'ON (CPU加速)' if args.use_torchscript else 'OFF'}")
    Logger("=" * 70)
    
    world_size = args.num_workers
    
    Logger(f"\n🔥 Launching {world_size} DDP workers...")
    
    import torch.multiprocessing as mp
    mp.set_start_method('spawn', force=True)
    
    mp.spawn(
        train_worker,
        args=(world_size, args),
        nprocs=world_size,
        join=True
    )
    
    Logger("\n✅ All DDP workers finished!")


if __name__ == '__main__':
    main()
