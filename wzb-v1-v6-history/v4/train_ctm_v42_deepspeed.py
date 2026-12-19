#!/usr/bin/env python3
"""
Bri CTM PI A2A MOE-L v4.2-Infinite — DeepSpeed ZeRO-2 优化版训练脚本

优化目标:
- 使用ZeRO-2分片优化器状态和梯度 (节省33%内存)
- 启用FP16混合精度 (再省20%+内存，提速30-50%)
- CPU Offload优化器状态 (进一步降低GPU/内存压力)

预期效果:
- 内存: 540GB → ~280-320GB (节省40-48%)
- 速度: 提升30-50% (FP16加速)

用法:
    deepspeed train_ctm_v42_deepspeed.py --deepspeed ds_config_zero2.json --num_workers 6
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
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
import torch.multiprocessing as mp

# DeepSpeed导入
import deepspeed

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
                audio_inputs_list.append(ai if ai is not None else None)
                
                alen = item.get('audio_lens')
                audio_lens_list.append(alen if alen is not None else None)
            else:
                continue
                
        except Exception as e:
            print(f"[WARNING] collate_fn error: {e}")
            continue
    
    if not input_ids_list:
        return None
    
    batch_size = len(input_ids_list)
    
    # 找最大序列长度进行padding
    max_seq_len = max(ids.size(-1) for ids in input_ids_list)
    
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
        # input_ids: (9, T) → pad to (9, max_seq_len)
        seq_len = min(input_ids_list[i].size(-1), max_seq_len)
        channels = min(input_ids_list[i].size(0), 9)
        padded_input_ids[i, :channels, :seq_len] = input_ids_list[i][:channels, :seq_len]
        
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
                    padded_audio_lens[i] = audio_len
                elif audio_input.dim() == 2:
                    # (9, T) 格式
                    channels = min(audio_input.size(0), 9)
                    padded_audio_inputs[i, :channels, :audio_len] = audio_input[:channels]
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
    """单个DDP worker进程（DeepSpeed版本）"""
    
    # 设置DeepSpeed需要的环境变量
    os.environ['LOCAL_RANK'] = str(rank)
    
    from transformers import AutoTokenizer
    
    # 初始化分布式环境
    dist.init_process_group(
        backend='gloo',
        rank=rank,
        world_size=world_size,
        timeout=torch.distributed.default_pg_timeout
    )
    
    cores_per_worker = 192 // world_size
    start_core = rank * cores_per_worker
    end_core = start_core + cores_per_worker - 1
    
    # 设置CPU亲和性（NUMA感知）
    try:
        os.sched_setaffinity(0, range(start_core, end_core + 1))
    except:
        pass
    
    device = torch.device('cpu')
    
    if rank == 0:
        log_rank0 = Logger
        
        log_rank0(f"\n{'='*70}")
        log_rank0(f" 🚀 Bri CTM PI A2A MOE-L v4.2-Infinite — DeepSpeed ZeRO-2 Training")
        log_rank0(f"    Workers: {world_size} (ZeRO-2 + FP16)")
        log_rank0(f"    Batch: {args.batch_size} × {args.accumulation_steps} accum")
        log_rank0(f"    Effective BS: {args.batch_size * world_size * args.accumulation_steps}")
        log_rank0(f"    Cores: {start_core}-{end_core} ({cores_per_worker} cores/worker)")
        log_rank0(f"{'='*70}\n")
    else:
        def log_rank0(*args, **kwargs):
            pass
    
    # 加载数据集
    from dataset.cached_omni_dataset import CachedOmniDataset
    from transformers import AutoTokenizer
    
    tokenizer = AutoTokenizer.from_pretrained('DATA_ROOT/minimind-o/minimind-o-master/model')
    
    dataset = CachedOmniDataset(
        data_path=args.data_path,
        tokenizer=tokenizer,
        cache_dir='DATA_ROOT/minimind-oDATA_ROOT/audio_cache',
        max_length=args.max_seq_len
    )
    
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_loader_workers,
        sampler=sampler,
        collate_fn=collate_fn,
        pin_memory=False,  # CPU模式不需要pin_memory
        drop_last=True
    )
    
    if rank == 0:
        log_rank0(f"Dataset loaded: {len(dataset)} samples")
        log_rank0(f"DataLoader ready: {len(loader)} batches/worker × {world_size} workers")
    
    # 构建模型
    from model.model_v42_infinite import BriCTMPIA2AMoEConfigV42_Infinite, MiniMindDSBriLLMOmniV42_Infinite
    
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
        log_rank0("\n🏗️ Building v4.2-Infinite model with DeepSpeed...")
        start_build = time.time()
    
    model = MiniMindDSBriLLMOmniV42_Infinite(
        config,
        enable_dual_stream=(args.enable_dual_stream == 1),
        enable_cmew=(args.enable_cmew == 1)).to(device)
    
    if rank == 0:
        build_time = time.time() - start_build
        log_model_params(model)
        log_rank0(f"Model built in {build_time:.1f}s")
    
    # ===== DeepSpeed 初始化 =====
    if rank == 0:
        log_rank0("\n⚡ Initializing DeepSpeed (ZeRO-2)...")
    
    # DeepSpeed配置
    ds_config_path = args.deepspeed_config if hasattr(args, 'deepspeed_config') and args.deepspeed_config else 'ds_config_zero2.json'
    
    model_engine, optimizer, _, _ = deepspeed.initialize(
        model=model,
        model_parameters=[p for p in model.parameters() if p.requires_grad],
        config=ds_config_path
    )
    
    if rank == 0:
        log_rank0(f"✅ DeepSpeed initialized successfully!")
        log_rank0(f"   ZeRO Stage: 2 (Optimizer + Gradient partitioning)")
        log_rank0(f"   FP16 Enabled: True")
        log_rank0(f"   CPU Offload: Optimizer states to CPU")
    
    # 训练循环
    global_step = 0
    epoch = 0
    monitor = CPUMonitor()
    
    start_time = time.time()
    
    if rank == 0:
        log_rank0(f"\n{'='*70}")
        log_rank0(" Starting Training...")
        log_rank0(f"{'='*70}")
    
    for epoch in range(args.num_epochs):
        if rank == 0:
            log_rank0(f"\n{'='*70}")
            log_rank0(f" Epoch {epoch+1}/{args.num_epochs}")
            log_rank0(f"{'='*70}")
        
        sampler.set_epoch(epoch)
        
        model_engine.train()
        
        epoch_loss_sum = 0.0
        epoch_text_loss_sum = 0.0
        epoch_audio_loss_sum = 0.0
        num_batches = 0
        
        progress_bar = tqdm(loader, desc=f"Epoch {epoch+1}", 
                          disable=(rank != 0),
                          total=len(loader))
        
        for step_idx, batch in enumerate(progress_bar):
            if batch is None:
                continue
            
            try:
                # 获取数据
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
                
                # 前向传播 (DeepSpeed自动处理FP16)
                outputs = model_engine(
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
                
                # 反向传播和优化步骤 (DeepSpeed处理梯度同步)
                model_engine.backward(loss)
                model_engine.step()
                
                # 统计
                epoch_loss_sum += loss.item()
                epoch_text_loss_sum += text_loss.item() if isinstance(text_loss, torch.Tensor) else 0.0
                epoch_audio_loss_sum += audio_loss.item() if isinstance(audio_loss, torch.Tensor) else 0.0
                num_batches += 1
                
                global_step += 1
                
                # 日志输出
                if args.log_every > 0 and global_step % args.log_every == 0 and rank == 0:
                    avg_loss = epoch_loss_sum / num_batches
                    avg_text = epoch_text_loss_sum / num_batches
                    avg_audio = epoch_audio_loss_sum / num_batches
                    
                    elapsed = time.time() - start_time
                    cpu_util = monitor.get_utilization()
                    
                    log_rank0(f"[v42-ZeRO2] Epoch:[{epoch+1}/{args.num_epochs}]({global_step}), "
                             f"loss: {avg_loss:.4f}, text: {avg_text:.4f}, audio: {avg_audio:.4f}, "
                             f"lr: {optimizer.param_groups[0]['lr']:.6f}, cpu: {cpu_util:.1f}%, "
                             f"elapsed: {elapsed/60:.0f}min")
                    
                    # 内存监控
                    try:
                        import psutil
                        process = psutil.Process(os.getpid())
                        mem_gb = process.memory_info().rss / 1024**3
                        log_rank0(f"   [Memory] RSS: {mem_gb:.1f}GB (Worker {rank})")
                    except:
                        pass
                
                # 调试信息（前几步）
                if rank == 0 and step_idx < 3:
                    log_rank0(f"   [DEBUG] Step {step_idx}: loss={loss.item():.6f}, "
                             f"text_loss={text_loss.item() if isinstance(text_loss, torch.Tensor) else text_loss:.6f}")
            
            except Exception as e:
                if rank == 0:
                    log_rank0(f"[ERROR] Step {step_idx}: {e}")
                    import traceback
                    traceback.print_exc()
                continue
        
        # Epoch结束统计
        if num_batches > 0 and rank == 0:
            avg_epoch_loss = epoch_loss_sum / num_batches
            avg_text_loss = epoch_text_loss_sum / num_batches
            avg_audio_loss = epoch_audio_loss_sum / num_batches
            
            log_rank0(f"\n✅ Epoch {epoch+1} 完成:")
            log_rank0(f"   Avg Loss: {avg_epoch_loss:.4f}")
            log_rank0(f"   Avg Text Loss: {avg_text_loss:.4f}")
            log_rank0(f"   Avg Audio Loss: {avg_audio_loss:.4f}")
            log_rank0(f"   Batches: {num_batches}")
        
        # 保存检查点 (使用DeepSpeed的保存机制)
        if (epoch + 1) % args.save_every == 0:
            save_dir = f"DATA_ROOT/minimind-o/checkpoints/v42_zero2_epoch{epoch+1}"
            if rank == 0:
                log_rank0(f"\n💾 Saving checkpoint to {save_dir}...")
            
            model_engine.save_checkpoint(save_dir)
            
            if rank == 0:
                log_rank0(f"   ✅ Checkpoint saved!")
    
    # 训练完成
    if rank == 0:
        total_time = time.time() - start_start_time
        log_rank0(f"\n{'='*70}")
        log_rank0(f" 🎉 Training Completed!")
        log_rank0(f"    Total Time: {total_time/3600:.2f} hours")
        log_rank0(f"    Final Epoch: {args.num_epochs}")
        log_rank0(f"{'='*70}")
    
    cleanup_distributed()


def main():
    parser = argparse.ArgumentParser(description='Bri CTM v4.2-Infinite DeepSpeed Training')
    
    # 数据参数
    parser.add_argument('--data_path', type=str, default='DATA_ROOT/minimind-o/dataset/sft_a2a.parquet')
    parser.add_argument('--max_seq_len', type=int, default=350)
    
    # 模型参数
    parser.add_argument('--hidden_size', type=int, default=896)
    parser.add_argument('--sifu_hidden_size', type=int, default=128)
    parser.add_argument('--num_thinker_layers', type=int, default=12)
    parser.add_argument('--num_talker_layers', type=int, default=8)
    parser.add_argument('--intermediate_size', type=int, default=3584)
    parser.add_argument('--vocab_size', type=int, default=6400)
    parser.add_argument('--rope_base', type=float, default=10000.0)
    
    # MoE参数
    parser.add_argument('--num_experts', type=int, default=16)
    parser.add_argument('--num_experts_per_tok', type=int, default=2)
    parser.add_argument('--capacity_factor', type=float, default=1.25)
    parser.add_argument('--enable_reroute', type=int, default=1)
    parser.add_argument('--enable_dual_stream', type=int, default=1)
    parser.add_argument('--enable_cmew', type=int, default=1)
    
    # 训练参数
    parser.add_argument('--num_workers', type=int, default=6)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--accumulation_steps', type=int, default=4)
    parser.add_argument('--num_epochs', type=int, default=20)
    parser.add_argument('--log_every', type=int, default=10)
    parser.add_argument('--save_every', type=int, default=5)
    parser.add_argument('--num_loader_workers', type=int, default=2)
    
    # DeepSpeed参数
    parser.add_argument('--deepspeed_config', type=str, default='ds_config_zero2.json',
                       help='Path to DeepSpeed configuration file')
    parser.add_argument('--local_rank', type=int, default=-1,
                       help='local rank passed by distributed launcher')
    parser.add_argument('--master_port', type=int, default=12358,
                       help='Master port for distributed training')
    
    args = parser.parse_args()
    
    # 设置分布式环境变量
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = str(args.master_port)
    
    world_size = args.num_workers
    
    print(f"\n{'='*70}")
    print(f" 🚀 Bri CTM PI A2A MOE-L v4.2-Infinite — DEEPSPEED ZER0-2 OPTIMIZED")
    print(f"    Workers: {world_size} (each ~45-50GB with ZeRO-2, total ~270-300GB)")
    print(f"    Effective batch: {args.batch_size} × {world_size} × {args.accumulation_steps} = {args.batch_size * world_size * args.accumulation_steps}")
    print(f"    Position Encoding: RoPE (∞ positions)")
    print(f"    State Update: Gated Cumsum (O(1) decode)")
    print(f"    Optimization: ZeRO-2 + FP16 + CPU Offload")
    print(f"{'='*70}\n")
    
    print(f"🔥 Launching {world_size} DDP workers with DeepSpeed...")
    
    mp.spawn(train_worker, args=(world_size, args), nprocs=world_size, join=True)


if __name__ == '__main__':
    main()
