"""
CTM v4.1 Light版本训练脚本 (~0.1B参数, 架构验证用)

与原版区别:
- hidden_size: 768 → 256 (3x缩小)
- sifu_hidden_size: 96 → 32
- num_hidden_layers: 10 → 6
- num_talker_hidden_layers: 6 → 3
- intermediate_size: 3072 → 1024
- num_experts: 12 → 6
- shared_expert_n_layers: 2 → 1

预期参数量: ~90-110M (vs 原版1636M)
预期显存占用: ~2-4GB (vs 原版10GB)
预期batch_size: 8-16 (vs 原版2)
预期GPU利用率: 60%+ (vs 原版15%)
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
os.environ['DEEPSPEED_ADM_CPU_MEMORY_EFFICIENT'] = '1'
os.environ['TORCH_CUDA_ARCH_LIST'] = ''
os.environ['DS_BUILD_FUSED_ADAM'] = '0'
os.environ['DS_BUILD_FUSED_LAMB'] = '0'
os.environ['DS_BUILD_SPARSE_ATTN'] = '0'
os.environ['DS_BUILD_TRANSFORMER'] = '0'
os.environ['DS_BUILD_STOCHASTIC_TRANSFORMER'] = '0'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader, Dataset
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ===== DeepSpeed 初始化 (带CUDA版本兼容修复) =====
if os.environ.get('USE_DEEPSPEED', '1') == '1':
    _saved_cuda_version = None
    if hasattr(torch, 'version') and hasattr(torch.version, 'cuda'):
        _saved_cuda_version = torch.version.cuda
    
    import deepspeed.ops.op_builder as ds_op_builder
    _is_compatible_original = ds_op_builder.OpBuilder.is_compatible
    ds_op_builder.OpBuilder.is_compatible = lambda self, verbose=True: True
    
    import deepspeed
    if _saved_cuda_version:
        torch.version.cuda = _saved_cuda_version


def Logger(msg):
    ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print(f"[{ts}] {msg}")
    sys.stdout.flush()


class GPUMonitor:
    def __init__(self, device='cuda:0'):
        self.device = device
    
    def get_utilization(self):
        try:
            result = os.popen(f'nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader -i 0').read()
            return int(result.strip()) if result.strip() else 0
        except:
            return 0


class GPUAverageMonitor:
    def __init__(self, window_size=50):
        self.window_size = window_size
        self.values = []
    
    def add(self, value):
        self.values.append(value)
        if len(self.values) > self.window_size:
            self.values.pop(0)
    
    def average(self):
        return sum(self.values) / len(self.values) if self.values else 0


def log_model_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    Logger(f"   Total params: {total/1e6:.2f}M")
    Logger(f"   Trainable: {trainable/1e6:.2f}M")


def collate_fn(batch):
    if not batch or all(b is None for b in batch):
        return None
    
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    
    input_ids = torch.stack([b[0] for b in batch])
    labels = torch.stack([b[1] for b in batch])
    audio_labels = torch.stack([b[2] for b in batch])
    
    audio_inputs_list = [b[3] for b in batch]
    if audio_inputs_list[0] is not None:
        max_len = max(ai.size(1) for ai in audio_inputs_list)
        padded = []
        for ai in audio_inputs_list:
            if ai.size(1) < max_len:
                ai = F.pad(ai, (0, max_len - ai.size(1)))
            padded.append(ai)
        audio_inputs = torch.cat(padded, dim=0).unsqueeze(1)
    else:
        audio_inputs = None
    
    audio_lens = torch.tensor([b[4] for b in batch], dtype=torch.long)
    
    pixel_values_list = [b[5] for b in batch]
    if pixel_values_list[0] is not None:
        max_h = max(pv.size(1) for pv in pixel_values_list)
        max_w = max(pv.size(2) for pv in pixel_values_list)
        padded_pv = []
        for pv in pixel_values_list:
            h, w = pv.shape[1], pv.shape[2]
            pad_h, pad_w = max_h - h, max_w - w
            pv = F.pad(pv, (0, pad_w, 0, pad_h))
            padded_pv.append(pv)
        pixel_values = torch.stack(padded_pv)
    else:
        pixel_values = None
    
    spk_emb_list = [b[6] for b in batch]
    if spk_emb_list[0] is not None:
        spk_emb = torch.stack(spk_emb_list)
    else:
        spk_emb = None
    
    return {
        'input_ids': input_ids,
        'labels': labels,
        'audio_labels': audio_labels,
        'audio_inputs': audio_inputs,
        'audio_lens': audio_lens,
        'pixel_values': pixel_values,
        'spk_emb': spk_emb,
    }


def train_epoch(epoch, loader, total_steps, model, optimizer, scaler, args,
               wandb=None, gpu_monitor=None, gpu_avg_monitor=None):
    model.train()
    last_step = -1
    
    ckpt_path = f'DATA_ROOT/minimind-o/out/sft_bri_ctm_pi_a2a_moe_light_ckpt.pt'
    if os.path.exists(ckpt_path):
        try:
            ckpt = torch.load(ckpt_path, map_location='cpu')
            last_step = ckpt.get('step', -1)
            Logger(f"📂 Resuming from step {last_step}")
        except:
            pass
    
    epoch_loss_sum = 0.0
    epoch_count = 0
    
    for step, batch in enumerate(loader):
        if step <= last_step:
            continue
        
        if batch is None:
            continue
        
        input_ids = batch.get('input_ids')
        labels = batch.get('labels')
        
        if input_ids is None or labels is None:
            continue
            
        input_ids = input_ids.to(args.device, non_blocking=True)
        labels = labels.to(args.device, non_blocking=True)
        audio_labels = batch.get('audio_labels', None)
        audio_inputs = batch.get('audio_inputs', None)
        audio_lens = batch.get('audio_lens', None)

        if audio_labels is not None:
            audio_labels = audio_labels.to(args.device, non_blocking=True)
        if audio_inputs is not None:
            audio_inputs = audio_inputs.to(args.device, non_blocking=True)
        if audio_lens is not None:
            audio_lens = audio_lens.to(args.device, non_blocking=True)
        
        # CPU模式不使用AMP，GPU模式使用autocast
        if args.device == 'cpu':
            outputs = model(
                input_ids=input_ids,
                labels=labels,
                audio_labels=audio_labels,
                audio_inputs=audio_inputs,
                audio_lens=audio_lens,
                position_ids=None
            )
        else:
            with autocast(enabled=True, dtype=torch.bfloat16 if args.amp_dtype == 'bfloat16' else torch.float16):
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
        audio_loss = outputs.get('audio_loss', torch.tensor(0))
        
        clip_val = getattr(args, 'grad_clip', 0.5)
        
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_val)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            current_lr = optimizer.param_groups[0]['lr']
        elif args.use_deepspeed:
            model.backward(loss)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_val)
            model.step()
            current_lr = model.optimizer.param_groups[0]['lr']
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_val)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            current_lr = optimizer.param_groups[0]['lr']
        
        # GPU监控
        gpu_cur = gpu_monitor.get_utilization() if gpu_monitor else 0
        gpu_avg_monitor.add(gpu_cur)
        gpu_avg = gpu_avg_monitor.average()
        
        epoch_loss_sum += loss.item()
        epoch_count += 1
        
        # 日志输出
        if step % 10 == 0:
            elapsed_per_step = (time.time() - start_time) / max(step + 1, 1)
            remaining_steps = total_steps * args.epochs - (epoch * total_steps + step)
            epoch_time_est = elapsed_per_step * total_steps / 60  # minutes per epoch
            
            print(f"\r[CTM-v4.1-Light] Epoch:[{epoch+1}/{args.epochs}]({step+1}/{total_steps}), "
                  f"loss: {loss.item():.4f}, text: {text_loss.item():.4f}, "
                  f"audio: {audio_loss.item():.4f}, lr: {current_lr:.6f}, "
                  f"gpu: {gpu_avg:.0f}% (avg), cur: {gpu_cur}%, "
                  f"epoch_time: {epoch_time_est:.0f}min", end='', flush=True)
            
            with open(args.log_file, 'a') as f:
                f.write(f"[CTM-v4.1-Light] Epoch:[{epoch+1}/{args.epochs}]({step+1}/{total_steps}), "
                        f"loss: {loss.item():.4f}, text: {text_loss.item():.4f}, "
                        f"audio: {audio_loss.item():.4f}, lr: {current_lr:.6f}, "
                        f"gpu: {gpu_avg:.0f}% (avg), cur: {gpu_cur}%, "
                        f"min/max: {min(gpu_avg_monitor.values):.0f}%-{max(gpu_avg_monitor.values):.0f}%, "
                        f"std: {np.std(gpu_avg_monitor.values):.1f}, "
                        f"epoch_time: {epoch_time_est:.0f}min\n")
        
        # 保存检查点
        if step > 0 and step % 500 == 0:
            save_dict = {
                'step': step,
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': loss.item(),
            }
            if args.use_deepspeed:
                save_dict['model_state_dict'] = model.module.state_dict()
            torch.save(save_dict, ckpt_path)
            Logger(f"💾 Checkpoint saved at step {step}")


def main():
    parser = argparse.ArgumentParser(description="CTM v4.1 Light Training")
    
    # 数据
    parser.add_argument('--data_path', type=str, default='DATA_ROOT/minimind-o/dataset/sft_a2a.parquet')
    # Light版本默认不加载预训练权重（维度不匹配）
    parser.add_argument('--from_weight', type=str, default='')  # 留空则随机初始化
    parser.add_argument('--save_weight', type=str, default='sft_bri_ctm_pi_a2a_moe_light')
    parser.add_argument('--max_seq_len', type=int, default=352)
    parser.add_argument('--mode', type=str, default='all')
    
    # ===== LIGHT版本核心配置 =====
    parser.add_argument('--hidden_size', type=int, default=256)       # 768→256 (3x缩小)
    parser.add_argument('--sifu_hidden_size', type=int, default=32)   # 96→32
    parser.add_argument('--num_hidden_layers', type=int, default=6)  # 10→6
    parser.add_argument('--num_talker_hidden_layers', type=int, default=3)  # 6→3
    parser.add_argument('--intermediate_size', type=int, default=1024)  # 3072→1024
    parser.add_argument('--use_moe', type=int, default=1)
    parser.add_argument('--num_experts', type=int, default=6)          # 12→6
    parser.add_argument('--num_experts_per_tok', type=int, default=2)
    parser.add_argument('--use_shared_expert', type=int, default=1)
    parser.add_argument('--shared_expert_ratio', type=float, default=1.0)
    parser.add_argument('--shared_expert_n_layers', type=int, default=1)  # 2→1
    parser.add_argument('--shared_expert_vector_gate', type=int, default=1)
    parser.add_argument('--enable_dual_stream', type=int, default=1)
    parser.add_argument('--enable_cmew', type=int, default=1)
    parser.add_argument('--enable_overflow_reroute', type=int, default=1)
    parser.add_argument('--capacity_factor', type=float, default=1.25)
    parser.add_argument('--router_aux_loss_coef', type=float, default=0.002)
    parser.add_argument('--balance_loss_coef', type=float, default=0.02)
    parser.add_argument('--diversity_loss_coef', type=float, default=0.0005)
    parser.add_argument('--aux_loss_weight', type=float, default=0.1)
    
    # 训练超参 (极限优化版 - 1TB RAM + 192核CPU)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=64)          # 16→64 (1TB内存充足!)
    parser.add_argument('--accumulation_steps', type=int, default=1)   # 2→1 (大批次无需累积)
    parser.add_argument('--learning_rate', type=float, default=2e-4)   # 提高学习率 (大批次)
    parser.add_argument('--grad_clip', type=float, default=1.0)        # 放宽梯度裁剪
    parser.add_argument('--warmup_steps', type=int, default=100)       # 减少预热 (快速进入)
    parser.add_argument('--min_lr_ratio', type=float, default=0.1)
    parser.add_argument('--amp_dtype', type=str, default='float32')    # CPU使用float32
    parser.add_argument('--use_deepspeed', type=int, default=0)        # 关闭DS
    parser.add_argument('--use_grad_checkpoint', type=int, default=0)  # 关闭GC (内存够用)
    parser.add_argument('--num_workers', type=int, default=72)         # 128→72 (PyTorch建议值)
    parser.add_argument('--prefetch_factor', type=int, default=16)     # 32→16 (平衡预取)
    parser.add_argument('--num_threads', type=int, default=8)          # 新增: PyTorch线程数
    parser.add_argument('--preload_to_memory', type=int, default=1)    # 新增: 全量预加载到RAM
    parser.add_argument('--cache_dir', type=str, default='DATA_ROOT/minimind-o/audio_cache')
    parser.add_argument('--log_file', type=str, default='DATA_ROOT/minimind-o/training_bri_ctm_pi_a2a_moe_light.log')
    parser.add_argument('--deepspeed_config', type=str, 
                        default='DATA_ROOT/minimind-o/minimind-o-master/trainer/ds_config_zero_offload.json')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--local_rank', type=int, default=0)  # DeepSpeed launcher support
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'])  # CPU/GPU选择
    args = parser.parse_args()
    
    args.device = args.device  # 使用用户指定的设备
    
    open(args.log_file, 'w').close()
    
    Logger("=" * 60)
    Logger("🚀 Starting CTM v4.1 **LIGHT** Training")
    Logger(f"   Epochs: {args.epochs}")
    Logger(f"   Batch size: {args.batch_size} × {args.accumulation_steps} accum = {args.batch_size * args.accumulation_steps} eff")
    Logger(f"   Max seq len: {args.max_seq_len}")
    Logger(f"   Learning rate: {args.learning_rate}")
    Logger(f"   Warmup steps: {args.warmup_steps}")
    Logger("=" * 60)
    
    # ===== PyTorch多线程优化 (利用全部CPU核心) =====
    import torch
    num_threads = getattr(args, 'num_threads', 8)
    torch.set_num_threads(num_threads)
    torch.set_num_interop_threads(num_threads * 2)  # 线程间并行
    import os
    os.environ['OMP_NUM_THREADS'] = str(num_threads)
    os.environ['MKL_NUM_THREADS'] = str(num_threads)
    os.environ['OPENBLAS_NUM_THREADS'] = str(num_threads)
    Logger(f"\n⚡ PyTorch线程优化:")
    Logger(f"   Intra-op threads: {torch.get_num_threads()}")
    Logger(f"   Inter-op threads: {torch.get_num_interop_threads()}")
    Logger(f"   Workers: {args.num_workers}")
    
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
        moe_intermediate_size=args.intermediate_size,
        use_shared_expert=(args.use_shared_expert == 1),
        shared_expert_ratio=args.shared_expert_ratio,
        shared_expert_n_layers=args.shared_expert_n_layers,
        enable_overflow_reroute=(args.enable_overflow_reroute == 1),
        enable_dual_stream=(args.enable_dual_stream == 1),
        enable_cmew=(args.enable_cmew == 1),
        batch_size=args.batch_size,
        accumulation_steps=args.accumulation_steps,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        max_seq_len=args.max_seq_len,
        use_grad_checkpoint=(args.use_grad_checkpoint == 1),
    )
    
    Logger("=" * 60)
    Logger("🔥 Creating CTM v4.1 **LIGHT** Model...")
    Logger(f"   Hidden: {config.hidden_size}, SiFu: {config.sifu_hidden_size}")
    Logger(f"   Thinker: {config.num_hidden_layers}L, Talker: {config.num_talker_hidden_layers}L")
    Logger(f"   MoE: {config.num_experts} experts (top-{config.num_experts_per_tok})")
    Logger(f"   Shared Expert: {config.shared_expert_n_layers}L")
    Logger(f"   Dual-Stream: {'ON' if config.enable_dual_stream else 'OFF'}")
    Logger(f"   CMEW: {'ON' if config.enable_cmew else 'OFF'}")
    Logger("=" * 60)
    
    model = MiniMindDSBriLLMOmniV41(
        config,
        enable_dual_stream=config.enable_dual_stream,
        enable_cmew=config.enable_cmew
    ).to(args.device)
    
    info = model.get_model_info()
    log_model_params(model)
    Logger(f"\n📊 Model Info:")
    for k, v in info.items():
        Logger(f"   {k}: {v}")
    
    if args.from_weight and os.path.exists(args.from_weight):
        Logger(f"\n📂 Loading pretrained weights from: {args.from_weight}")
        state_dict = torch.load(args.from_weight, map_location=args.device)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            Logger(f"   Missing keys ({len(missing)}): OK for size mismatch")
        if unexpected:
            Logger(f"   Unexpected keys ({len(unexpected)}): Ignored")
        Logger("   ✅ Weights loaded (partial match for different sizes)")
    
    # ===== Optimizer & DeepSpeed =====
    scaler = None
    
    if args.use_deepspeed:
        ds_config = {
            "train_batch_size": args.batch_size * args.accumulation_steps,  # 8*4=32
            "train_micro_batch_size_per_gpu": args.batch_size,
            "gradient_accumulation_steps": args.accumulation_steps,
            "bf16": {"enabled": True},
            "zero_optimization": {
                "stage": 2,
                "offload_optimizer": {"device": "cpu", "pin_memory": True},
                "offload_param": {"device": "cpu", "pin_memory": True},
                "overlap_comm": True,
                "contiguous_gradients": True,
                "reduce_bucket_size": 5e7,
                "allgather_bucket_size": 5e7,
            },
            "zero_force_ds_cpu_optimizer": False,
            "gradient_clipping": args.grad_clip,
            "steps_per_print": 100,
            "optimizer": {
                "type": "AdamW",
                "params": {
                    "lr": args.learning_rate,
                    "betas": [0.9, 0.95],
                    "weight_decay": 0.01,
                },
            },
            "scheduler": {
                "type": "WarmupDecayLR",
                "params": {
                    "total_num_steps": 100000,
                    "warmup_num_steps": args.warmup_steps,
                    "warmup_min_lr": args.learning_rate * args.min_lr_ratio,
                    "warmup_max_lr": args.learning_rate,
                },
            },
        }
        
        try:
            model_engine, optimizer, _, _ = deepspeed.initialize(
                model=model,
                model_parameters=model.parameters(),
                config_params=ds_config,
            )
            Logger("✅ DeepSpeed initialized (ZeRO-2 + CPU Offload)")
            model = model_engine
            scaler = None
        except Exception as e:
            Logger(f"⚠️ DeepSpeed failed: {e}, fallback to PyTorch")
            args.use_deepspeed = False
            optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate,
                                     betas=(0.9, 0.95), weight_decay=0.01)
            scaler = None
    else:
        optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate,
                                 betas=(0.9, 0.95), weight_decay=0.01)
        scaler = None
    
    # ===== Dataset =====
    Logger(f"\n📂 Loading dataset from: {args.data_path}")
    
    from transformers import AutoTokenizer
    tokenizer_path = 'DATA_ROOT/minimind-o/minimind-o-master/model'
    if not os.path.exists(os.path.join(tokenizer_path, 'tokenizer.json')):
        tokenizer_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'model')
    
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    
    if args.cache_dir and os.path.isdir(os.path.join(args.cache_dir, 'audio_cache')):
        from dataset.cached_omni_dataset import CachedOmniDataset
        Logger(f"Using CachedOmniDataset: {args.cache_dir}")
        dataset = CachedOmniDataset(
            data_path=args.data_path,
            tokenizer=tokenizer,
            cache_dir=args.cache_dir,
            max_length=args.max_seq_len,
        )
    else:
        from dataset.omni_dataset import OmniDataset
        dataset = OmniDataset(
            data_path=args.data_path,
            tokenizer=tokenizer,
            max_length=args.max_seq_len,
        )
    
    Logger(f"✅ Dataset loaded: {len(dataset)} samples")
    
    # ===== 内存预加载 (利用1TB RAM) =====
    if getattr(args, 'preload_to_memory', 0) == 1:
        import time as preload_time
        Logger(f"\n🚀 Preloading ALL data to memory (1TB RAM available)...")
        start_preload = preload_time.time()
        
        class MemoryPreloadedDataset(Dataset):
            def __init__(self, original_dataset):
                self.data = []
                self.max_length = original_dataset.max_length if hasattr(original_dataset, 'max_length') else 352
                Logger(f"   Loading {len(original_dataset)} samples to RAM...")
                
                for idx in range(len(original_dataset)):
                    if idx % 10000 == 0:
                        Logger(f"   Progress: {idx}/{len(original_dataset)} ({100*idx/len(original_dataset):.1f}%)")
                    try:
                        sample = original_dataset[idx]
                        if sample is not None:
                            self.data.append(sample)
                    except Exception as e:
                        if idx % 10000 == 0:
                            Logger(f"   Warning: Failed to load sample {idx}: {e}")
                        continue
                
                Logger(f"   ✅ Loaded {len(self.data)} samples to RAM")
                Logger(f"   Estimated memory: ~{len(self.data) * 50 / 1024:.1f} GB")
            
            def __len__(self):
                return len(self.data)
            
            def __getitem__(self, idx):
                return self.data[idx]
        
        dataset = MemoryPreloadedDataset(dataset)
        preload_duration = preload_time.time() - start_preload
        Logger(f"⚡ Preload completed in {preload_duration:.1f}s ({preload_duration/60:.1f} min)")
        Logger(f"📊 All data now in RAM - ZERO disk I/O during training!")
    
    from torch.utils.data import Sampler, BatchSampler
    class SimpleSampler(Sampler):
        def __init__(self, data_source, shuffle=True, seed=42):
            self.data_source = data_source
            self.shuffle = shuffle
            self.seed = seed
            self.generator = torch.Generator().manual_seed(seed)
        
        def __iter__(self):
            n = len(self.data_source)
            if self.shuffle:
                indices = torch.randperm(n, generator=self.generator).tolist()
            else:
                indices = list(range(n))
            return iter(indices)
        
        def __len__(self):
            return len(self.data_source)
    
    sampler = SimpleSampler(dataset, shuffle=True, seed=args.seed)
    batch_sampler = BatchSampler(sampler, batch_size=args.batch_size, drop_last=False)
    
    # 极限优化DataLoader配置
    loader = DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=args.num_workers,                    # 64 workers (极限并行)
        pin_memory=(args.device == 'cuda'),             # CPU模式不需要pin_memory
        prefetch_factor=getattr(args, 'prefetch_factor', 32),  # 32 (激进预取)
        drop_last=False,
        collate_fn=collate_fn,
        persistent_workers=True if args.num_workers > 0 else False,
    )
    
    Logger(f"✅ DataLoader ready: {len(loader)} batches/epoch")
    
    # ===== GPU Monitor =====
    gpu_monitor = GPUMonitor(args.device)
    gpu_avg_monitor = GPUAverageMonitor(window_size=100)
    
    global start_time
    start_time = time.time()
    
    # ===== Training Loop =====
    for epoch in range(args.epochs):
        Logger(f"\n{'='*60}")
        Logger(f"🚀 Epoch {epoch+1}/{args.epochs}")
        Logger(f"{'='*60}")
        
        train_epoch(epoch, loader, len(loader), model, optimizer, scaler, args,
                   wandb=None, gpu_monitor=gpu_monitor, gpu_avg_monitor=gpu_avg_monitor)
        
        # Save checkpoint
        save_path = f"DATA_ROOT/minimind-o/out/{args.save_weight}_light_epoch{epoch+1}.pth"
        state_dict = model.module.state_dict() if args.use_deepspeed else model.state_dict()
        torch.save({
            'epoch': epoch,
            'model_state_dict': state_dict,
            'optimizer_state_dict': optimizer.state_dict() if not args.use_deepspeed else model.optimizer.state_dict(),
            'config': config,
        }, save_path)
        Logger(f"💾 Saved: {save_path}")
    
    Logger("\n" + "=" * 60)
    Logger("🎉 Training Complete!")
    Logger("=" * 60)


if __name__ == "__main__":
    main()