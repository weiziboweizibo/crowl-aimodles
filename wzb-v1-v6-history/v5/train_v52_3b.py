#!/usr/bin/env python3
"""
BriLLM v5.2 3B Mini - GPU加速训练脚本

目标: 在RTX 5070 12GB上高效训练3B模型
预期:
- 显存占用: ~6-8GB (BF16) ✅ 完全可装入!
- GPU利用率: >80% ✅ 真正GPU加速!
- Batch Size: 8-16 (vs 23B的BS=1)
- 速度: 0.1-0.5s/batch (vs 23B的734s!) ⚡⚡⚡

配置:
- Model: ~3B params (等比例缩小v5.2)
- Precision: BF16 Mixed Precision
- Optimizer: AdamW (LR=1e-4, 适合小模型)
- Data: sft_a2a.parquet (414K真实样本)
"""

import os, sys, time, argparse, math, warnings, gc
from datetime import datetime

warnings.filterwarnings('ignore')

# 启用GPU
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['OMP_NUM_THREADS'] = '64'
os.environ['MKL_NUM_THREADS'] = '64'

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

torch.set_num_threads(64)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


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
        audio_labels = torch.randint(1, self.audio_vocab_size, (1, self.max_len))
        return input_ids, labels, audio_labels


def collate_fn(batch):
    ids_list, labs_list, al_list = [], [], []
    
    for item in batch:
        if not isinstance(item, (tuple, list)) or len(item) < 5:
            continue
        try:
            ids_list.append(item[0])
            labs_list.append(item[1])
            al_list.append(item[2] if len(item) > 2 else None)  # item[2]=audio_labels, NOT item[4]!
        except Exception:
            continue
    
    if len(ids_list) == 0:
        return None
        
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
        
        if al_list[i] is not None and hasattr(al_list[i], 'size'):
            AL = min(al_list[i].size(-1), max_S)
            al_ch = min(al_list[i].size(0), 8)
            p_al[i, :al_ch, :AL] = al_list[i][:al_ch, :AL].clamp(0, 1024)
    
    return {'input_ids': p_ids, 'labels': p_labs, 'audio_labels': p_al}


def main():
    parser = argparse.ArgumentParser(description='BriLLM v5.2 3B GPU Training')
    parser.add_argument('--data_path', type=str, default='./dataset/sft_a2a.parquet')
    parser.add_argument('--bs', type=int, default=8, help='Batch size (GPU can handle more!)')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=1e-4, help='LR for 3B model (can be higher than 23B)')
    parser.add_argument('--max_len', type=int, default=350)
    parser.add_argument('--vocab', type=int, default=6400)
    parser.add_argument('--use_fake_data', action='store_true')
    parser.add_argument('--log_every', type=int, default=10)
    parser.add_argument('--precision', type=str, default='bf16', choices=['fp32', 'bf16'])
    parser.add_argument('--gradient_accumulation_steps', type=int, default=4)
    parser.add_argument('--max_grad_norm', type=float, default=1.0)
    parser.add_argument('--warmup_steps', type=int, default=500)
    args = parser.parse_args()

    print("=" * 80)
    print(f"🚀 BriLLM v5.2 3B MINI - GPU ACCELERATED TRAINING")
    print(f"   Target GPU: RTX 5070 12GB")
    print(f"   Precision: {args.precision.upper()}")
    print(f"   Batch Size: {args.bs} × {args.gradient_accumulation_steps} accum = {args.bs * args.gradient_accumulation_steps} effective")
    print(f"   Learning Rate: {args.lr}")
    print("=" * 80)

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🎮 Device: {device}")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        print(f"   CUDA: {torch.version.cuda}")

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
        num_workers=8,
        pin_memory=True,
        prefetch_factor=4,
        persistent_workers=True,
        collate_fn=collate_fn,
        drop_last=True
    )
    
    dt_load = time.time() - t0
    print(f"  ✅ Dataset: {len(ds):,} samples | Batches: {len(loader):,} | Time: {dt_load:.1f}s")

    # Model
    print("\n🏗️ Building 3B model...")
    t0 = time.time()
    
    from model.model_v52_3b import MiniMindDSBriLLMOmniV52_3B_SegmentedLoop, BriCTMV52_3BConfig
    
    config = BriCTMV52_3BConfig(
        vocab_size=args.vocab,
        hidden_size=512,           # 3B核心: 小维度
        intermediate_size=2048,     # 3B核心: 小FFN
        num_attention_heads=16,
        num_key_value_heads=4,
        num_experts=8,             # 3B核心: 少专家
        prelude_layers=1,
        talker_layers=31,          # 3B核心: 浅层网络
        total_static_depth=32,
        audio_vocab_size=1025,
        init_std=0.02,
        enable_adc_loop=True,
        loop_hidden_size=512,
    )
    
    model = MiniMindDSBriLLMOmniV52_3B_SegmentedLoop(config)
    
    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  📊 Total: {params/1e9:.2f}B | Trainable: {trainable/1e9:.2f}B")
    print(f"  ⏱️ Model built in {time.time()-t0:.1f}s")

    # Move to GPU with precision
    print(f"\n🎮 Moving to {device} ({args.precision})...")
    t0 = time.time()
    
    if args.precision == 'bf16':
        model = model.to(device=device, dtype=torch.bfloat16)
        print("  ✅ BF16 mixed precision enabled")
    elif args.precision == 'fp16':
        model = model.half().to(device)
        print("  ⚠️ FP16 (may have precision issues)")
    else:
        model = model.to(device)
        print("  ℹ️ FP32 (stable but slow)")
    
    if torch.cuda.is_available():
        gpu_mem_after = torch.cuda.memory_allocated() / 1e9
        print(f"  💾 GPU Memory after model: {gpu_mem_after:.1f} GB / 12 GB")
    
    print(f"  ⏱️ Move time: {time.time()-t0:.1f}s")

    # Optimizer (higher LR for small model!)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.01
    )
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=max(100, len(loader) // 10),
        eta_min=args.lr * 0.1
    )
    
    # AMP Scaler for FP16
    scaler = torch.cuda.amp.GradScaler(enabled=(args.precision == 'fp16'))
    
    print(f"\n⚙️ Optimizer: AdamW (LR={args.lr})")
    print(f"   Scheduler: Cosine Warm-Restarts")
    print(f"   Gradient Clip: {args.max_grad_norm}")

    # Training loop
    print(f"\n{'='*80}")
    print("🎯 Starting 3B Training (GPU ACCELERATED)")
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
        model.train()
        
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
                        outputs = model(
                            input_ids=input_ids,
                            labels=labels,
                            audio_labels=audio_labels
                        )
                elif args.precision == 'fp16':
                    with torch.cuda.amp.autocast():
                        outputs = model(
                            input_ids=input_ids,
                            labels=labels,
                            audio_labels=audio_labels
                        )
                else:
                    outputs = model(
                        input_ids=input_ids,
                        labels=labels,
                        audio_labels=audio_labels
                    )
                
                loss = outputs.get('loss', None)
                
                if loss is not None:
                    if step_idx < 5 or step_idx % 100 == 0:
                        print(f"[DEBUG] Step {step_idx}: forward OK, loss={loss.item():.4f}")
                
                if loss is None or torch.isnan(loss) or torch.isinf(loss):
                    nan_count += 1
                    if nan_count % 20 == 0:
                        print(f"[WARN] NaN/None loss ({nan_count} times)")
                    continue
                
                # Normalize loss
                normalized_loss = loss / args.gradient_accumulation_steps
                
                # Backward
                try:
                    if args.precision == 'fp16':
                        scaler.scale(normalized_loss).backward()
                    else:
                        normalized_loss.backward()
                except RuntimeError as be:
                    if "out of memory" in str(be):
                        print(f"[ERROR] OOM at BACKWARD step {step_idx}: {be}")
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        gc.collect()
                        continue
                    raise be
                
                grad_accum_counter += 1
                
                # Step optimizer
                if grad_accum_counter >= args.gradient_accumulation_steps:
                    # Gradient clipping
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.max_grad_norm)
                    
                    # Check gradients
                    grad_norm = sum(p.grad.norm().item() for p in model.parameters() if p.grad is not None)
                    if math.isnan(grad_norm) or math.isinf(grad_norm):
                        nan_count += 1
                        optimizer.zero_grad(set_to_none=True)
                    else:
                        if args.precision == 'fp16':
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            optimizer.step()
                    
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    grad_accum_counter = 0
                    global_step += 1
                
                # Stats
                loss_val = loss.item()
                epoch_loss += loss_val
                epoch_batches += 1
                
                text_loss = outputs.get('text_loss', torch.tensor(0)).item()
                audio_loss = outputs.get('audio_loss', torch.tensor(0)).item()
                epoch_text_loss += text_loss
                epoch_audio_loss += audio_loss
                
                current_lr = optimizer.param_groups[0]["lr"]
                pbar.set_postfix({
                    'loss': f'{loss_val:.4f}',
                    'text': f'{text_loss:.3f}',
                    'audio': f'{audio_loss:.3f}',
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
                    
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] Ep{epoch+1}({step_idx+1}/{len(loader)}) "
                          f"loss:{loss_val:.4f} text:{text_loss:.3f} audio:{audio_loss:.3f} "
                          f"lr:{current_lr:.2e} "
                          f"mem:{gpu_mem:.1f}G speed:{speed:.1f}b/s step:{global_step}")
            
            except RuntimeError as e:
                if "out of memory" in str(e):
                    print(f"[ERROR] OOM: {e}")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    gc.collect()
                    continue
                else:
                    raise e
            
            except Exception as e:
                import traceback
                print(f"[ERROR] Step error: {e}")
                traceback.print_exc()
                if 'unpack' in str(e):
                    continue
                raise e
        
        # Epoch end
        avg_loss = epoch_loss / max(epoch_batches, 1)
        avg_text = epoch_text_loss / max(epoch_batches, 1)
        avg_audio = epoch_audio_loss / max(epoch_batches, 1)
        epoch_time = time.time() - epoch_time
        
        print(f"\n✅ Epoch {epoch+1}: Loss={avg_loss:.4f} (text={avg_text:.3f}, audio={avg_audio:.3f}) "
              f"Time={epoch_time/3600:.2f}h Speed={epoch_batches/(epoch_time/3600):.0f}b/h")
        
        # Save best
        if avg_loss < best_loss:
            best_loss = avg_loss
            save_path = f"./out/v52_3b_best_epoch{epoch+1}_loss{avg_loss:.4f}.pth"
            print(f"   🎉 New best! Saving to {save_path}")
            torch.save({
                'epoch': epoch+1,
                'global_step': global_step,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_loss': best_loss,
                'config': config.__dict__,
                'args': vars(args),
                'scaler_state_dict': scaler.state_dict() if args.precision == 'fp16' else None,
            }, save_path)
        
        # Checkpoint every 5 epochs
        if (epoch+1) % 5 == 0:
            ckpt_path = f"./out/v52_3b_ckpt_epoch{epoch+1}.pth"
            print(f"💾 Checkpoint: {ckpt_path}")
            torch.save({
                'epoch': epoch+1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, ckpt_path)
    
    print(f"\n{'='*80}")
    print(f"🎉 3B Training Completed!")
    print(f"   Epochs: {args.epochs} | Best Loss: {best_loss:.4f} | Steps: {global_step:,}")
    print(f"   NaN Count: {nan_count}")
    print(f"{'='*80}")


if __name__ == '__main__':
    main()