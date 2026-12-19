#!/usr/bin/env python3
"""
BriLLM v5.2 0.4B Nano - GPU加速训练脚本

目标: 在RTX 4080S 16GB上高效训练0.4B模型
预期:
- 显存占用: ~5-7GB (BF16) ✅ 完美装入!
- Batch Size: 4-8 (vs 3B的BS=1)
- 速度: 10-30+ it/s ⚡⚡⚡
- max_len: 192-256 (vs 3B的96)

配置:
- Model: ~0.4B params (等比例缩小v5.2)
- Precision: BF16 Mixed Precision
- Optimizer: AdamW (LR=1e-4, 适合小模型)
- Data: sft_a2a.parquet (414K真实样本)
"""

import os, sys, time, argparse, math, warnings, gc
from datetime import datetime

warnings.filterwarnings('ignore')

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
            al_list.append(item[2] if len(item) > 2 else None)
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
    parser = argparse.ArgumentParser(description='BriLLM v5.2 0.4B Nano GPU Training')
    parser.add_argument('--data_path', type=str, default='./dataset/sft_a2a.parquet')
    parser.add_argument('--bs', type=int, default=4, help='Batch size (smaller model = larger BS!)')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=1e-4, help='LR for 0.4B model')
    parser.add_argument('--max_len', type=int, default=192)
    parser.add_argument('--vocab', type=int, default=6400)
    parser.add_argument('--use_fake_data', action='store_true')
    parser.add_argument('--log_every', type=int, default=50)
    parser.add_argument('--precision', type=str, default='bf16', choices=['fp32', 'bf16'])
    parser.add_argument('--gradient_accumulation_steps', type=int, default=8)
    parser.add_argument('--max_grad_norm', type=float, default=1.0)
    parser.add_argument('--warmup_steps', type=int, default=200)
    args = parser.parse_args()

    print("=" * 80)
    print(f"🚀 BriLLM v5.2 0.4B NANO - GPU ACCELERATED TRAINING")
    print(f"   Target GPU: RTX 4080 SUPER 16GB")
    print(f"   Precision: {args.precision.upper()}")
    print(f"   Batch Size: {args.bs} × {args.gradient_accumulation_steps} accum = {args.bs * args.gradient_accumulation_steps} effective")
    print(f"   Learning Rate: {args.lr}")
    print(f"   Max Length: {args.max_len}")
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
        hidden_size=320,           # 0.4B核心: 超小维度
        intermediate_size=1280,     # 0.4B核心: 小FFN
        num_attention_heads=8,
        num_key_value_heads=2,
        num_experts=6,             # 0.4B核心: 少专家
        prelude_layers=1,
        talker_layers=19,          # 0.4B核心: 超浅层网络
        total_static_depth=20,
        audio_vocab_size=1025,
        init_std=0.02,
        enable_adc_loop=True,
        loop_hidden_size=320,
    )
    
    model = MiniMindDSBriLLMOmniV52_04B_SegmentedLoop(config)
    
    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  📊 Total: {params/1e6:.1f}M | Trainable: {trainable/1e6:.1f}M")
    print(f"  ⏱️ Model built in {time.time()-t0:.1f}s")
    
    # Show loop configuration info
    print(f"\n🔄 Segmented Loop Configuration:")
    print(f"   Status: {'ENABLED ✅' if config.enable_segmented_loop else 'DISABLED ❌ (16GB VRAM insufficient)'}")
    print(f"   T_max per segment: {config.segments_config[0]['max_loops'] if config.segments_config else 'N/A'}", end='')
    if len(config.segments_config) > 1:
        print(f",{config.segments_config[1]['max_loops']}", end='')
        if len(config.segments_config) > 2:
            print(f',...,{config.segments_config[-1]["max_loops"]}', end='')
    print(f" (A-H: {[s['max_loops'] for s in config.segments_config]})")
    total_t = sum(s['max_loops'] for s in config.segments_config)
    print(f"   Max Total Loops: {total_t}")
    if not config.enable_segmented_loop:
        print(f"   ⚠️ To enable loops: use GPU with 24GB+ VRAM or reduce max_len to ≤48")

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
        total_gpu = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  💾 GPU Memory after model: {gpu_mem_after:.1f} GB / {total_gpu:.1f} GB ({gpu_mem_after/total_gpu*100:.1f}%)")
    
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
    
    scaler = torch.cuda.amp.GradScaler(enabled=(args.precision == 'fp16'))
    
    print(f"\n⚙️ Optimizer: AdamW (LR={args.lr})")
    print(f"   Scheduler: Cosine Warm-Restarts")
    print(f"   Gradient Clip: {args.max_grad_norm}")

    # Training loop
    print(f"\n{'='*80}")
    print("🎯 Starting 0.4B NANO Training (GPU ACCELERATED)")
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
                
                # Fix: If all labels are -100, use input_ids as causal LM labels
                if labels is not None and (labels == -100).all():
                    if input_ids.dim() == 3:
                        causal_labels = input_ids[:, 0, 1:].clone()
                    else:
                        causal_labels = input_ids[:, 1:].clone()
                    if causal_labels.shape[-1] != labels.shape[-1]:
                        min_len = min(causal_labels.shape[-1], labels.shape[-1])
                        causal_labels = causal_labels[:, :min_len]
                    labels = causal_labels
                    if step_idx < 2:
                        print(f"[FIX] Replaced all-(-100) labels with causal LM labels, sample: {labels[0,:10].tolist()}")
                    
                    # Recompute loss with new labels
                    with torch.cuda.amp.autocast(dtype=torch.bfloat16) if args.precision == 'bf16' else torch.no_grad() if False else torch.no_grad():
                        pass
                    outputs = model(input_ids=input_ids, labels=labels, audio_labels=audio_labels)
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
                        if nan_count <= 2 and outputs.get('logits') is not None:
                            logits = outputs['logits']
                            print(f"       logits: min={logits.min().item():.4f}, max={logits.max().item():.4f}, has_nan={torch.isnan(logits).any().item()}, has_inf={torch.isinf(logits).any().item()}")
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
            save_path = f"./out/v52_04b_best_epoch{epoch+1}_loss{avg_loss:.4f}.pth"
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
            ckpt_path = f"./out/v52_04b_ckpt_epoch{epoch+1}.pth"
            print(f"💾 Checkpoint: {ckpt_path}")
            torch.save({
                'epoch': epoch+1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, ckpt_path)
    
    print(f"\n{'='*80}")
    print(f"🎉 0.4B NANO Training Completed!")
    print(f"   Epochs: {args.epochs} | Best Loss: {best_loss:.4f} | Steps: {global_step:,}")
    print(f"   NaN Count: {nan_count}")
    print(f"{'='*80}")


if __name__ == '__main__':
    main()
