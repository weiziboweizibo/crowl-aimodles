"""
CTM v4.1 Light版本 v3 - 单进程超高CPU利用率训练
目标: CPU利用率 ≥ 80% (192核服务器) + 内存安全 (<100GB)

核心策略:
1. 单进程模式 (避免DDP重复内存)
2. PyTorch Intra-op threads = 48 (最大化单操作并行度)
3. Inter-op threads = 4 (并行执行多个操作)
4. 大batch_size (32) 充分利用CPU缓存
5. 数据流式加载 (不预加载, 按需读取)

用法:
    python train_sft_ctm_bri_llm_omni_v41_light_v3.py --device cpu
"""

import os
import sys
import time
import math
import json
import argparse
from datetime import datetime
from tqdm import tqdm

# ===== 关键：在导入torch前设置环境变量 =====
os.environ['OMP_NUM_THREADS'] = '48'     # OpenMP最大线程数
os.environ['MKL_NUM_THREADS'] = '48'     # MKL最大线程数
os.environ['OPENBLAS_NUM_THREADS'] = '48'
os.environ['MKL_DYNAMIC'] = 'FALSE'

os.environ['DS_SKIP_CUDA_CHECK'] = '1'
os.environ['DEEPSPEED_ADM_ALLOW_CUDA_MISMATCH'] = '1'

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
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


def main():
    parser = argparse.ArgumentParser(description='CTM v4.1 Light v3 - Single Process High CPU Utilization')
    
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
    
    # 设备配置
    parser.add_argument('--device', type=str, default='cpu', choices=['cuda', 'cpu'])
    
    # JIT编译
    parser.add_argument('--use_jit', type=int, default=1)           # 启用JIT加速
    
    # ===== 训练超参 (v4 - 超大batch提升CPU利用率) =====
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=128)         # 超大batch (最大化CPU利用!)
    parser.add_argument('--accumulation_steps', type=int, default=1)   # 不需要累积
    parser.add_argument('--learning_rate', type=float, default=2e-4)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--warmup_steps', type=int, default=100)
    parser.add_argument('--min_lr_ratio', type=float, default=0.1)
    
    # 数据配置
    parser.add_argument('--data_path', type=str, default='DATA_ROOT/minimind-o/dataset/sft_a2a.parquet')
    parser.add_argument('--output_dir', type=str, default='DATA_ROOT/minimind-o/out/light_v3')
    parser.add_argument('--cache_dir', type=str, default='DATA_ROOT/minimind-o/audio_cache')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--log_every', type=int, default=10)
    
    # DataLoader配置
    parser.add_argument('--num_workers', type=int, default=8)           # DataLoader workers
    parser.add_argument('--prefetch_factor', type=int, default=2)
    
    # 线程配置
    parser.add_argument('--intra_op_threads', type=int, default=48)     # PyTorch intra-op threads
    parser.add_argument('--inter_op_threads', type=int, default=4)      # PyTorch inter-op threads
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    Logger("=" * 70)
    Logger("🚀 CTM v4.1 Light v3 - SINGLE PROCESS HIGH CPU MODE")
    Logger(f"   Target: ≥80% CPU utilization on 192-core server")
    Logger(f"   Batch size: {args.batch_size} × {args.accumulation_steps} accum = {args.batch_size * args.accumulation_steps} eff")
    Logger(f"   OMP threads: {args.intra_op_threads}")
    Logger(f"   Inter-op threads: {args.inter_op_threads}")
    Logger("=" * 70)
    
    # ===== PyTorch线程优化 (关键!) =====
    torch.set_num_threads(args.intra_op_threads)
    torch.set_num_interop_threads(args.inter_op_threads)
    
    Logger(f"\n⚡ PyTorch Thread Config:")
    Logger(f"   Intra-op threads: {torch.get_num_threads()} (每个操作的并行度)")
    Logger(f"   Inter-op threads: {torch.get_num_interop_threads()} (同时执行的操作数)")
    
    # 设置设备
    device = torch.device(args.device)
    Logger(f"\n📱 Device: {device}")
    
    # ===== 加载数据集 (单次加载!) =====
    from transformers import AutoTokenizer
    from dataset.cached_omni_dataset import CachedOmniDataset
    
    Logger("\n📦 Loading dataset...")
    start_load = time.time()
    
    dataset = CachedOmniDataset(
        data_path=args.data_path,
        tokenizer=AutoTokenizer.from_pretrained("DATA_ROOT/minimind-o/minimind-o-master/model"),
        cache_dir=args.cache_dir,
        max_length=352,
    )
    
    load_time = time.time() - start_load
    Logger(f"✅ Dataset loaded in {load_time:.1f}s: {len(dataset)} samples")
    
    # 创建DataLoader
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=False,
        prefetch_factor=args.prefetch_factor,
        drop_last=False,
        collate_fn=collate_fn,
        persistent_workers=True,
    )
    
    Logger(f"DataLoader ready: {len(loader)} batches/epoch")
    
    # ===== 构建模型 (只构建一次!) =====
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
    log_model_params(model)
    
    # ===== JIT编译优化 (加速前向/反向传播) =====
    if args.use_jit:
        Logger("\n🔥 Enabling JIT compilation for CPU acceleration...")
        try:
            model = torch.jit.script(model)
            Logger("   ✅ JIT script compilation successful")
        except Exception as e:
            Logger(f"   ⚠️ JIT compilation failed: {e}")
            Logger("   Falling back to eager mode")
    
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
    total_start_time = time.time()
    
    Logger(f"\n{'='*60}\n Starting Training...\n{'='*60}")
    
    for epoch in range(args.epochs):
        Logger(f"\n{'='*60}\n Epoch {epoch+1}/{args.epochs}\n{'='*60}")
        
        epoch_loss_sum = 0.0
        epoch_text_loss_sum = 0.0
        epoch_audio_loss_sum = 0.0
        epoch_steps = 0
        epoch_start_time = time.time()
        
        model.train()
        
        progress_bar = tqdm(enumerate(loader), total=len(loader), desc=f'Epoch {epoch+1}')
        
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
                
                # 日志输出
                if global_step % args.log_every == 0:
                    current_lr = optimizer.param_groups[0]['lr']
                    avg_loss = epoch_loss_sum / epoch_steps
                    avg_text = epoch_text_loss_sum / epoch_steps
                    avg_audio = epoch_audio_loss_sum / epoch_steps
                    
                    elapsed = (time.time() - total_start_time) / 60  # minutes
                    cpu_util = cpu_monitor.get_utilization()
                    
                    log_msg = f'[CTM-v4.1-Light-v3] Epoch:[{epoch+1}/{args.epochs}]({global_step}), '
                    log_msg += f'loss: {avg_loss:.4f}, text: {avg_text:.4f}, audio: {avg_audio:.4f}, '
                    log_msg += f'lr: {current_lr:.6f}, cpu: {cpu_util:.1f}% (avg), '
                    log_msg += f'elapsed: {elapsed:.0f}min'
                    
                    Logger(log_msg)
                    
                    progress_bar.set_postfix({
                        'loss': f'{avg_loss:.4f}',
                        'cpu': f'{cpu_util:.0f}%',
                        'lr': f'{current_lr:.6f}'
                    })
        
        # Epoch结束统计
        avg_epoch_loss = epoch_loss_sum / max(epoch_steps, 1)
        epoch_time = (time.time() - epoch_start_time) / 60
        
        Logger(f"\n✅ Epoch {epoch+1} completed! Avg Loss: {avg_epoch_loss:.4f}, Time: {epoch_time:.1f}min")
        
        if avg_epoch_loss < best_loss:
            best_loss = avg_epoch_loss
            save_path = os.path.join(args.output_dir, 'llm_light_v3_best.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': best_loss,
                'config': config.__dict__,
            }, save_path)
            Logger(f"💾 Best model saved to {save_path}")
    
    # 训练完成
    total_time = (time.time() - total_start_time) / 3600
    Logger(f"\n🎉 Training completed! Total time: {total_time:.2f} hours")
    Logger(f"   Final best loss: {best_loss:.4f}")


if __name__ == '__main__':
    main()
