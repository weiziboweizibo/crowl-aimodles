#!/usr/bin/env python3
"""
BriLLM v5.2 0.4B Nano - DeepSpeed ZeRO-3 + CPU Offload 训练脚本

特性:
- DeepSpeed ZeRO-3: 参数+梯度+优化器状态全部分片到CPU
- CPU Offload: 将优化器状态移到CPU内存
- BF16混合精度
- 支持完整分段循环（解决OOM！）

预期显存: ~4-6GB (vs 原来的12GB+)
预期速度: 3-6 it/s (比无循环慢，但能运行!)
"""

import os, sys, time, argparse, math, warnings, gc
from datetime import datetime

warnings.filterwarnings('ignore')

os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['OMP_NUM_THREADS'] = '64'
os.environ['MKL_NUM_THREADS'] = '64'
os.environ['DEEPSPEED_USE_MPI'] = '0'  # Disable MPI for single GPU
os.environ['RANK'] = '0'
os.environ['WORLD_SIZE'] = '1'
os.environ['LOCAL_RANK'] = '0'

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

torch.set_num_threads(64)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import deepspeed


class FakeDataset(Dataset):
    def __init__(self, vocab_size, max_len, num_samples=10000, audio_vocab_size=1025):
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.num_samples = num_samples
        self.audio_vocab_size = audio_vocab_size

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        input_ids = torch.randint(1, self.vocab_size, (9, self.max_len))
        labels = torch.randint(1, self.vocab_size, (self.max_len,))
        audio_labels = torch.randint(0, self.audio_vocab_size, (self.max_len,))
        return {
            'input_ids': input_ids,
            'labels': labels,
            'audio_labels': audio_labels
        }


def collate_fn(batch):
    input_ids = torch.stack([item['input_ids'] for item in batch])
    labels = torch.stack([item['labels'] for item in batch])
    audio_labels = torch.stack([item['audio_labels'] for item in batch])
    return {'input_ids': input_ids, 'labels': labels, 'audio_labels': audio_labels}


def main():
    parser = argparse.ArgumentParser(description='BriLLM v5.2 0.4B - DeepSpeed Training')
    parser.add_argument('--local_rank', type=int, default=-1)
    
    # Data args
    parser.add_argument('--data_path', type=str, default='./dataset/sft_a2a.parquet')
    parser.add_argument('--bs', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--max_len', type=int, default=192)
    parser.add_argument('--vocab', type=int, default=6400)
    parser.add_argument('--use_fake_data', action='store_true')
    parser.add_argument('--log_every', type=int, default=50)
    parser.add_argument('--precision', type=str, default='bf16', choices=['fp32', 'bf16'])
    parser.add_argument('--gradient_accumulation_steps', type=int, default=16)
    parser.add_argument('--max_grad_norm', type=float, default=1.0)
    
    # DeepSpeed args
    parser.add_argument('--deepspeed', action='store_true', default=True)
    parser.add_argument('--deepspeed_config', type=str, default='./ds_config_04b.json')
    
    args = parser.parse_args()

    print("=" * 80)
    print(f"🚀 BriLLM v5.2 0.4B NANO - DEEPSPEED ZERO-3 + CPU OFFLOAD")
    print(f"   Target GPU: RTX 4080 SUPER 16GB")
    print(f"   Precision: {args.precision.upper()}")
    print(f"   Batch Size: {args.bs} × {args.gradient_accumulation_steps} accum = {args.bs * args.gradient_accumulation_steps} effective")
    print(f"   Learning Rate: {args.lr}")
    print(f"   Max Length: {args.max_len}")
    print(f"   DeepSpeed Config: {args.deepspeed_config}")
    print("=" * 80)

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🎮 Device: {device}")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Dataset
    print("\n📦 Loading dataset...")
    t0 = time.time()
    
    if args.use_fake_data:
        ds = FakeDataset(args.vocab, args.max_len, num_samples=10000)
        print("  ⚠️ Using FAKE data (for quick test)")
    else:
        from dataset.cached_omni_dataset import CachedOmniDataset
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained('./model')
        ds = CachedOmniDataset(
            data_path=args.data_path,
            tokenizer=tok,
            cache_dir='./dataset/audio_cache',
            max_length=args.max_len
        )
    
    loader = DataLoader(
        ds,
        batch_size=args.bs,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        prefetch_factor=2,
        persistent_workers=False,
        collate_fn=collate_fn,
        drop_last=True
    )
    
    dt_load = time.time() - t0
    print(f"  ✅ Dataset: {len(ds):,} samples | Batches: {len(loader):,} | Time: {dt_load:.1f}s")

    # Model
    print("\n🏗️ Building 0.4B Nano model...")
    t0 = time.time()
    
    from model.model_v52_04b import MiniMindDSBriLLMOmniV52_04B_SegmentedLoop, BriCTMV52_04BConfig
    
    config = BriCTMV52_04BConfig(
        vocab_size=args.vocab,
        hidden_size=320,
        intermediate_size=1280,
        num_attention_heads=8,
        num_key_value_heads=2,
        num_experts=6,
        prelude_layers=1,
        talker_layers=19,
        total_static_depth=20,
        audio_vocab_size=1025,
        init_std=0.02,
        enable_adc_loop=True,
        loop_hidden_size=320,
        enable_segmented_loop=True,
        segment_bridge_dim=320,
        enable_segment_bridge=True,
    )
    
    model = MiniMindDSBriLLMOmniV52_04B_SegmentedLoop(config)
    
    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  📊 Total: {params/1e6:.1f}M | Trainable: {trainable/1e6:.1f}M")
    print(f"  ⏱️ Model built in {time.time()-t0:.1f}s")

    t0 = time.time()
    
    model_parameters = [p for p in model.parameters() if p.requires_grad]
    
    # Don't create optimizer here - let DeepSpeed use config
    # optimizer = torch.optim.AdamW(...)
    # scheduler = ...
    
    print(f"  ⏱️ Model built in {time.time()-t0:.1f}s")

    # Initialize DeepSpeed (will create optimizer from ds_config)
    print("\n⚡ Initializing DeepSpeed ZeRO-3 + CPU Offload...")
    t0 = time.time()
    
    model_engine, optimizer, _, _ = deepspeed.initialize(
        model=model,
        config_params=args.deepspeed_config
    )
    
    print(f"  ✅ DeepSpeed initialized in {time.time()-t0:.1f}s")
    
    if torch.cuda.is_available():
        gpu_mem_after = torch.cuda.memory_allocated() / 1e9
        total_gpu = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  💾 GPU Memory after DS init: {gpu_mem_after:.1f} GB / {total_gpu:.1f} GB ({gpu_mem_after/total_gpu*100:.1f}%)")
    
    print(f"\n⚙️ Optimizer: AdamW (LR={args.lr}) via DeepSpeed")
    print(f"   Scheduler: Cosine Warm-Restarts")
    print(f"   Gradient Clip: {args.max_grad_norm}")

    # Training loop
    print(f"\n{'='*80}")
    print("🎯 Starting 0.4B NANO Training with DEEPSPEED ZERO-3")
    print(f"{'='*80}")

    global_step = 0
    best_loss = float('inf')
    nan_count = 0
    grad_accum_counter = 0
    
    for epoch in range(args.epochs):
        print(f"\n--- Epoch {epoch+1}/{args.epochs} ---")
        epoch_loss = 0.0
        epoch_text_loss = 0.0
        epoch_audio_loss = 0.0
        epoch_batches = 0
        epoch_time = time.time()
        model_engine.train()
        
        pbar = tqdm(loader, desc=f'Ep{epoch+1}', dynamic_ncols=True)
        
        for step_idx, batch in enumerate(pbar):
            if batch is None:
                continue
            
            try:
                # Move data to GPU
                input_ids = batch['input_ids'].to(device, non_blocking=True)
                labels = batch['labels'].to(device, non_blocking=True)
                audio_labels = batch['audio_labels'].to(device, non_blocking=True)
                
                # Forward with autocast
                if args.precision == 'bf16':
                    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                        outputs = model_engine(
                            input_ids=input_ids,
                            labels=labels,
                            audio_labels=audio_labels
                        )
                else:
                    outputs = model_engine(
                        input_ids=input_ids,
                        labels=labels,
                        audio_labels=audio_labels
                    )
                
                loss = outputs.get('loss', None)
                
                if loss is not None:
                    if step_idx < 3:
                        tl = outputs.get('text_loss', torch.tensor(0))
                        al = outputs.get('audio_loss', torch.tensor(0))
                        tl_val_debug = f'{tl.item():.4f}' if tl is not None else 'None'
                        al_val_debug = f'{al.item():.4f}' if al is not None else 'None'
                        
                        loops_info = outputs.get('loops_info', {})
                        total_loops = sum(meta.get('actual_T', 0) for meta in loops_info.values()) if loops_info else 0
                        max_loops = sum(meta.get('max_T', 0) for meta in loops_info.values()) if loops_info else 0
                        loop_details = []
                        for seg_name, meta in loops_info.items():
                            actual = meta.get('actual_T', 0)
                            max_t = meta.get('max_T', 0)
                            conf = meta.get('final_confidence', 0)
                            eff = meta.get('efficiency', 0)
                            loop_details.append(f"{seg_name}:{actual}/{max_t}(conf={conf:.2f},eff={eff:.1%})")
                        loops_str = ' | '.join(loop_details) if loop_details else 'No segments'
                        
                        print(f"[DEBUG] Step {step_idx}: forward OK, loss={loss.item():.4f} text_loss={tl_val_debug} audio_loss={al_val_debug}")
                        print(f"[DEBUG]   🔄 Loops: total={total_loops}/{max_loops} | {loops_str}")
                        if step_idx == 0:
                            print(f"[DEBUG]   labels sample: {labels[0,:10].tolist() if labels.dim()==2 else labels[:10].tolist()}")
                            print(f"[DEBUG]   input_ids range: [{input_ids.min().item()}, {input_ids.max().item()}]")
                
                if loss is None or torch.isnan(loss) or torch.isinf(loss):
                    nan_count += 1
                    if nan_count <= 5 or nan_count % 200 == 0:
                        print(f"[WARN] NaN/None loss ({nan_count} times) at step {step_idx}")
                    continue
                
                # Normalize loss
                normalized_loss = loss / args.gradient_accumulation_steps
                
                # Backward using DeepSpeed
                try:
                    model_engine.backward(normalized_loss)
                except RuntimeError as be:
                    if "out of memory" in str(be):
                        print(f"[ERROR] OOM at BACKWARD step {step_idx}: {be}")
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        gc.collect()
                        continue
                    raise be
                
                grad_accum_counter += 1
                
                # Step optimizer using DeepSpeed
                if grad_accum_counter >= args.gradient_accumulation_steps:
                    model_engine.step()
                    grad_accum_counter = 0
                    global_step += 1
                
                # Stats
                loss_val = loss.item()
                epoch_loss += loss_val
                epoch_batches += 1
                
                text_loss = outputs.get('text_loss', torch.tensor(0))
                audio_loss = outputs.get('audio_loss', torch.tensor(0))
                tl_val = text_loss.item() if text_loss is not None else 0.0
                al_val = audio_loss.item() if audio_loss is not None else 0.0
                epoch_text_loss += tl_val
                epoch_audio_loss += al_val
                
                loops_info = outputs.get('loops_info', {})
                total_loops = sum(meta.get('actual_T', 0) for meta in loops_info.values()) if loops_info else 0
                max_possible_loops = sum(meta.get('max_T', 0) for meta in loops_info.values()) if loops_info else 0
                loop_detail = {name: f"{meta.get('actual_T', 0)}/{meta.get('max_T', 0)}" for name, meta in loops_info.items()} if loops_info else {}
                
                current_lr = optimizer.param_groups[0]["lr"]
                pbar.set_postfix({
                    'loss': f'{loss_val:.4f}',
                    'text': f'{tl_val:.3f}',
                    'audio': f'{al_val:.3f}',
                    'loops': f'{total_loops}',
                    'lr': f'{current_lr:.2e}'
                })
                
                # Log
                if global_step > 0 and global_step % args.log_every == 0:
                    if torch.cuda.is_available():
                        gpu_mem = torch.cuda.memory_allocated() / 1e9
                    else:
                        gpu_mem = 0
                    elapsed = time.time() - epoch_time
                    speed = (step_idx+1) / elapsed if elapsed > 0 else 0
                    
                    loops_str = ' '.join([f'{k}={v}' for k, v in loop_detail.items()])
                    
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] Ep{epoch+1}({step_idx+1}/{len(loader)}) "
                          f"loss:{loss_val:.4f} text:{tl_val:.3f} audio:{al_val:.3f} "
                          f"loops:[{loops_str}] total:{total_loops}/{max_possible_loops} "
                          f"lr:{current_lr:.2e} "
                          f"mem:{gpu_mem:.1f}G speed:{speed:.1f}b/s step:{global_step}")
            
            except Exception as e:
                print(f"[ERROR] Step {step_idx} failed: {e}")
                import traceback
                traceback.print_exc()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()
                continue
        
        # Epoch summary
        avg_loss = epoch_loss / max(epoch_batches, 1)
        avg_text = epoch_text_loss / max(epoch_batches, 1)
        avg_audio = epoch_audio_loss / max(epoch_batches, 1)
        ep_time = time.time() - epoch_time
        
        print(f"\n📊 Epoch {epoch+1} Summary:")
        print(f"   Loss: {avg_loss:.4f} (text={avg_text:.3f}, audio={avg_audio:.3f})")
        print(f"   Time: {ep_time:.1f}s ({ep_time/60:.1f}min)")
        print(f"   Batches: {epoch_batches:,} | NaN count: {nan_count}")
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            
            save_path = './checkpoints_v52_04b_ds'
            os.makedirs(save_path, exist_ok=True)
            
            client_state = {'epoch': epoch, 'global_step': global_step}
            
            model_engine.save_checkpoint(save_path, tag=f'best_epoch_{epoch+1}', client_state=client_state)
            print(f"   💾 Saved best checkpoint to {save_path}/best_epoch_{epoch+1}")

    print("\n" + "=" * 80)
    print("✅ Training Complete!")
    print(f"   Best Loss: {best_loss:.4f}")
    print(f"   Total Steps: {global_step:,}")
    print("=" * 80)


if __name__ == '__main__':
    main()
