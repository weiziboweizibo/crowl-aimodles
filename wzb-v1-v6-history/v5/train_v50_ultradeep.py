#!/usr/bin/env python3
"""
BriLLM CTM PI A2A C v5.0 UltraDeep — FP64 CPU Training Script

特性:
- 128层静态深度 + 128轮动态循环
- FP64高精度训练 (最大数值稳定性)
- DDP分布式CPU训练
- 音频-文本多模态联合训练
- 自适应深度控制(ADC)
- MoE专家混合网络

用法:
    python train_v50_ultradeep.py --num_workers 6 --batch_size 2 --log_every 10
"""

import os
import sys

# CPU线程优化
os.environ['OMP_NUM_THREADS'] = '8'
os.environ['MKL_NUM_THREADS'] = '8'
os.environ['OPENBLAS_NUM_THREADS'] = '8'
os.environ['MKL_DYNAMIC'] = 'FALSE'
os.environ['CUDA_VISIBLE_DEVICES'] = ''  # 强制CPU模式

import time
import argparse
from datetime import datetime
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
import torch.multiprocessing as mp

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


def collate_fn(batch):
    """
    处理CachedOmniDataset返回的tuple格式:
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
            # Support tuple format (OmniDataset returns this)
            if isinstance(item, (tuple, list)):
                if len(item) >= 5:
                    input_ids_list.append(item[0])      # (9, T) tensor
                    labels_list.append(item[1])          # (T,) text labels
                    audio_labels_list.append(item[2])   # (8, T) audio labels
                    audio_inputs_list.append(item[3])   # (1, 1, 560) or None
                    audio_lens_list.append(item[4])     # int
                else:
                    continue
            # Support dict format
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
    
    max_seq_len = max(ids.size(-1) for ids in input_ids_list)
    
    # Pad input_ids: (batch, 9, max_seq_len)
    padded_input_ids = torch.zeros(batch_size, 9, max_seq_len, dtype=torch.long)
    
    # Pad labels: (batch, max_seq_len)
    padded_labels = torch.zeros(batch_size, max_seq_len, dtype=torch.long)
    
    has_audio = (any(x is not None for x in audio_inputs_list) or 
                 any(x is not None for x in audio_labels_list))
    padded_audio_labels = None
    padded_audio_inputs = None
    padded_audio_lens = None
    
    if has_audio:
        first_audio_labels = audio_labels_list[0]
        if first_audio_labels is not None and first_audio_labels.dim() == 2:
            n_audio_layers = first_audio_labels.size(0)
            padded_audio_labels = torch.zeros(batch_size, n_audio_layers, max_seq_len, dtype=torch.long)
        
        valid_audio_inputs = [x for x in audio_inputs_list if x is not None]
        if valid_audio_inputs:
            max_audio_len = max(x.size(-1) for x in valid_audio_inputs)
            padded_audio_inputs = torch.zeros(batch_size, 9, max_audio_len, dtype=torch.float)
            padded_audio_lens = torch.zeros(batch_size, dtype=torch.long)
    
    for i in range(batch_size):
        seq_len = min(input_ids_list[i].size(-1), max_seq_len)
        channels = min(input_ids_list[i].size(0), 9)
        padded_input_ids[i, :channels, :seq_len] = input_ids_list[i][:channels, :seq_len]
        
        label_len = min(labels_list[i].size(-1), max_seq_len)
        padded_labels[i, :label_len] = labels_list[i][:label_len]
        
        if audio_labels_list[i] is not None and padded_audio_labels is not None:
            audio_label_len = min(audio_labels_list[i].size(-1), max_seq_len)
            if audio_labels_list[i].dim() == 2:
                n_layers = min(audio_labels_list[i].size(0), padded_audio_labels.size(1))
                padded_audio_labels[i, :n_layers, :audio_label_len] = audio_labels_list[i][:n_layers, :audio_label_len]
        
        if audio_inputs_list[i] is not None and padded_audio_inputs is not None:
            audio_input = audio_inputs_list[i]
            if audio_input.dim() >= 2:
                audio_len = audio_input.size(-1)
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
    """Single DDP worker process (v5.0 UltraDeep version)"""
    
    from transformers import AutoTokenizer
    
    # Initialize distributed environment
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = str(args.master_port)
    os.environ['LOCAL_RANK'] = str(rank)
    
    dist.init_process_group(
        backend='gloo',
        rank=rank,
        world_size=world_size,
        timeout=torch.distributed.default_pg_timeout
    )
    
    cores_per_worker = 192 // world_size
    start_core = rank * cores_per_worker
    end_core = start_core + cores_per_worker - 1
    
    try:
        os.sched_setaffinity(0, range(start_core, end_core + 1))
    except:
        pass
    
    device = torch.device('cpu')  # Force CPU mode
    
    if rank == 0:
        log_rank0 = Logger
        
        log_rank0(f"\n{'='*80}")
        log_rank0(f" 🚀 BriLLM CTM PI A2A C v5.0 UltraDeep Training")
        log_rank0(f"    Workers: {world_size} (FP64 Precision)")
        log_rank0(f"    Architecture: 128 layers + T≤128 loops")
        log_rank0(f"    Effective Depth: Up to 384 layers!")
        log_rank0(f"    Batch: {args.batch_size} × {args.accumulation_steps} accum")
        log_rank0(f"    Cores: {start_core}-{end_core} ({cores_per_worker} cores/worker)")
        log_rank0(f"{'='*80}\n")
    else:
        def log_rank0(*args, **kwargs):
            pass
    
    # Load dataset
    from dataset.cached_omni_dataset import CachedOmniDataset
    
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
        pin_memory=False,
        drop_last=True
    )
    
    if rank == 0:
        log_rank0(f"Dataset loaded: {len(dataset)} samples")
        log_rank0(f"DataLoader ready: {len(loader)} batches/worker × {world_size} workers")
    
    # Build v5.0 UltraDeep model with FP64 precision
    from model.model_v50_ultradeep import (
        MiniMindDSBriLLMOmniV50_UltraDeep,
        BriCTMConfigV50_UltraDeep
    )
    
    config = BriCTMConfigV50_UltraDeep(
        vocab_size=args.vocab_size,
        hidden_size=args.hidden_size,
        intermediate_size=args.intermediate_size,
        num_attention_heads=args.num_attention_heads,
        num_key_value_heads=args.num_kv_heads,
        prelude_layers=1,
        talker_layers=127,
        num_experts=args.num_experts,
        num_experts_per_tok=args.top_k,
        enable_adc_loop=True,
        max_loop_depth=args.max_loop_depth,
        loop_hidden_size=args.loop_hidden_size,
        torch_dtype="float64",  # FP64!
        use_gradient_checkpointing=True,
        audio_vocab_size=args.audio_vocab_size,
    )
    
    if rank == 0:
        log_rank0(f"\n🏗️ Building v5.0 UltraDeep Model (FP64)...")
        start_build = time.time()
    
    model = MiniMindDSBriLLMOmniV50_UltraDeep(config).to(device).double()  # Force FP64
    
    if rank == 0:
        build_time = time.time() - start_build
        log_rank0(f"Model built in {build_time:.1f}s")
        total_params = sum(p.numel() for p in model.parameters())
        log_rank0(f"Total parameters: {total_params / 1e6:.2f}M ({total_params / 1e9:.2f}B)")
    
    # Wrap with DDP
    model = DDP(model, device_ids=None, find_unused_parameters=True)
    
    # Optimizer (AdamW optimized for ultra-deep networks)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=(0.9, 0.999),
        eps=config.adamw_eps,  # 1e-10 for FP64 stability
        weight_decay=0.01,
    )
    
    # Learning rate scheduler (cosine with warmup)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=len(loader) * args.num_epochs * world_size // args.batch_size,
    )
    
    if rank == 0:
        log_rank0(f"\n{'='*80}")
        log_rank0(f" Starting Training...")
        log_rank0(f"{'='*80}")
    
    global_step = 0
    epoch = 0
    monitor = CPUMonitor()
    start_time = time.time()
    
    for epoch in range(args.num_epochs):
        if rank == 0:
            log_rank0(f"\n{'='*80}")
            log_rank0(f" Epoch {epoch+1}/{args.num_epochs}")
            log_rank0(f"{'='*80}")
        
        sampler.set_epoch(epoch)
        model.train()
        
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
                
                # Forward pass (v5.0 with ADC loop)
                outputs = model(
                    input_ids=input_ids,
                    labels=labels,
                    audio_labels=audio_labels,
                    audio_inputs=audio_inputs,
                    audio_lens=audio_lens,
                    position_ids=None
                )
                
                loss = outputs['loss']
                text_loss = outputs.get('text_loss')
                audio_loss_val = outputs.get('audio_loss')
                meta = outputs.get('meta', {})
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                
                # Gradient clipping (important for 128-layer network!)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=config.grad_clip_norm
                )
                
                optimizer.step()
                scheduler.step()
                
                # Statistics
                epoch_loss_sum += loss.item()
                if text_loss is not None:
                    epoch_text_loss_sum += text_loss.item()
                if audio_loss_val is not None:
                    epoch_audio_loss_sum += audio_loss_val.item()
                num_batches += 1
                
                global_step += 1
                
                # Logging
                if args.log_every > 0 and global_step % args.log_every == 0 and rank == 0:
                    avg_loss = epoch_loss_sum / num_batches
                    avg_text = epoch_text_loss_sum / num_batches if num_batches > 0 else 0
                    avg_audio = epoch_audio_loss_sum / num_batches if num_batches > 0 else 0
                    
                    elapsed = time.time() - start_time
                    cpu_util = monitor.get_utilization()
                    
                    log_rank0(f"[v5.0-UltraDeep] Epoch:[{epoch+1}/{args.num_epochs}]({global_step}), "
                             f"loss: {avg_loss:.4f}, text: {avg_text:.4f}, audio: {avg_audio:.4f}, "
                             f"lr: {optimizer.param_groups[0]['lr']:.8f}, cpu: {cpu_util:.1f}%, "
                             f"loop_depth: {meta.get('actual_depth', '?')} | "
                             f"elapsed: {elapsed/60:.0f}min")
                    
                    # Memory monitoring
                    try:
                        import psutil
                        process = psutil.Process(os.getpid())
                        mem_gb = process.memory_info().rss / 1024**3
                        log_rank0(f"   [Memory] RSS: {mem_gb:.1f}GB (Worker {rank})")
                    except:
                        pass
            
            except Exception as e:
                if rank == 0:
                    log_rank0(f"[ERROR] Step {step_idx}: {e}")
                    import traceback
                    traceback.print_exc()
                continue
        
        # Epoch completion statistics
        if num_batches > 0 and rank == 0:
            avg_epoch_loss = epoch_loss_sum / num_batches
            avg_text_loss = epoch_text_loss_sum / num_batches
            avg_audio_loss = epoch_audio_loss_sum / num_batches
            
            log_rank0(f"\n✅ Epoch {epoch+1} completed:")
            log_rank0(f"   Avg Loss: {avg_epoch_loss:.4f}")
            log_rank0(f"   Avg Text Loss: {avg_text_loss:.4f}")
            log_rank0(f"   Avg Audio Loss: {avg_audio_loss:.4f}")
            log_rank0(f"   Batches: {num_batches}")
        
        # Save checkpoint periodically
        if (epoch + 1) % args.save_every == 0:
            save_dir = f"DATA_ROOT/minimind-o/checkpoints/v50_ultradeep_epoch{epoch+1}"
            if rank == 0:
                log_rank0(f"\n💾 Saving checkpoint to {save_dir}...")
            
            if rank == 0:
                os.makedirs(save_dir, exist_ok=True)
            
            state_dict = {
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'epoch': epoch,
                'global_step': global_step,
                'config': config.__dict__,
            }
            
            if rank == 0:
                torch.save(state_dict, os.path.join(save_dir, 'checkpoint.pt'))
                log_rank0(f"   ✅ Checkpoint saved!")
            
            dist.barrier()
    
    # Training complete
    if rank == 0:
        total_time = time.time() - start_time
        log_rank0(f"\n{'='*80}")
        log_rank0(f" 🎉 Training Completed!")
        log_rank0(f"    Total Time: {total_time/3600:.2f} hours")
        log_rank0(f"    Final Epoch: {args.num_epochs}")
        log_rank0(f"{'='*80}")
    
    cleanup_distributed()


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps, min_lr_ratio=0.1):
    """Cosine learning rate schedule with warmup"""
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(min_lr_ratio, 0.5 * (1.0 + math.cos(math.pi * progress)))
    
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def main():
    parser = argparse.ArgumentParser(description='BriLLM CTM PI A2A C v5.0 UltraDeep Training')
    
    # Data parameters
    parser.add_argument('--data_path', type=str, default='DATA_ROOT/minimind-o/dataset/sft_a2a.parquet')
    parser.add_argument('--max_seq_len', type=int, default=350)
    
    # Model architecture parameters (v5.0 specific)
    parser.add_argument('--hidden_size', type=int, default=896)
    parser.add_argument('--intermediate_size', type=int, default=4864)
    parser.add_argument('--vocab_size', type=int, default=6400)
    parser.add_argument('--audio_vocab_size', type=int, default=1025)
    parser.add_argument('--num_attention_heads', type=int, default=32)
    parser.add_argument('--num_kv_heads', type=int, default=8)
    parser.add_argument('--num_experts', type=int, default=16)
    parser.add_argument('--top_k', type=int, default=2)
    parser.add_argument('--max_loop_depth', type=int, default=12)  # Start conservative
    parser.add_argument('--loop_hidden_size', type=int, default=512)
    
    # Training parameters
    parser.add_argument('--num_workers', type=int, default=6)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--accumulation_steps', type=int, default=4)
    parser.add_argument('--num_epochs', type=int, default=20)
    parser.add_argument('--learning_rate', type=float, default=3e-5)
    parser.add_argument('--warmup_steps', type=int, default=1000)
    parser.add_argument('--log_every', type=int, default=10)
    parser.add_argument('--save_every', type=int, default=5)
    parser.add_argument('--num_loader_workers', type=int, default=2)
    parser.add_argument('--master_port', type=int, default=12359)
    
    args = parser.parse_args()
    
    world_size = args.num_workers
    
    print(f"\n{'='*80}")
    print(f" 🚀 BriLLM CTM PI A2A C v5.0 ULTRADEEP (128 Layers × 128 Loops)")
    print(f"    Precision: FP64 (Maximum Numerical Stability)")
    print(f"    Workers: {world_size}")
    print(f"    Effective batch: {args.batch_size} × {world_size} × {args.accumulation_steps} = {args.batch_size * world_size * args.accumulation_steps}")
    print(f"    Max Loop Depth: {args.max_loop_depth} (adaptive)")
    print(f"{'='*80}\n")
    
    print(f"🔥 Launching {world_size} DDP workers for v5.0 UltraDeep training...")
    
    mp.spawn(train_worker, args=(world_size, args), nprocs=world_size, join=True)


if __name__ == '__main__':
    main()
