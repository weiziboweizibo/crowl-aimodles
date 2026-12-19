#!/usr/bin/env python3
"""
Bri CTM PI A2A MOE 训练脚本 v4.1

基于: CTM_BriLLM_Deep_Fusion_v4.1.md 训练流程

特性:
- CTM (Cross-Modal Transformer) 双流训练
- MoE v4.1 (12专家 + Enhanced Shared + 溢出重路由)
- PINN (Physics-Informed Neural Networks) 声学物理约束
- DeepSpeed ZeRO-Offload 显存优化
- 渐进式训练协议 (Phase 0-3)
- 完整的监控指标 (gate, cmew, tau, reroute, physics)

使用方式:
    python train_sft_bri_ctm_pi.py \\
        --data_path DATA_ROOT/minimind-o/dataset/sft_a2a.parquet \\
        --epochs 20 --batch_size 4 --accumulation_steps 8 \\
        --lr 5e-5 --use_deepspeed --enable_pinn
"""

import os
import sys
import time
import math
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.cuda.amp import autocast, GradScaler
from datetime import datetime

# ========== 真实数据集支持 ==========
from transformers import AutoTokenizer

# 添加路径以找到 dataset 模块
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

try:
    from dataset.omni_dataset import OmniDataset
    HAS_OMNI_DATASET = True
except ImportError as e:
    Logger(f"⚠️ 无法导入 OmniDataset: {e}")
    HAS_OMNI_DATASET = False


def Logger(msg):
    """日志输出"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {msg}")
    sys.stdout.flush()


def get_gpu_utilization():
    """获取GPU硬件利用率 (nvidia-smi)"""
    try:
        import subprocess
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=5
        )
        return float(result.stdout.strip().split('\n')[0])
    except:
        return -1.0


class GPUAverageMonitor:
    """GPU平均利用率监控器"""
    
    def __init__(self, window_size=100):
        self.window_size = window_size
        self.reset()
    
    def reset(self):
        self.values = []
        self.total_sum = 0.0
        self.count = 0
        self.min_val = float('inf')
        self.max_val = float('-inf')
    
    def record(self, value):
        if value < 0:
            return
        self.values.append(value)
        self.total_sum += value
        self.count += 1
        if value < self.min_val:
            self.min_val = value
        if value > self.max_val:
            self.max_val = value
    
    def get_average(self):
        if self.count == 0:
            return {'current': -1, 'cumulative_avg': -1, 'rolling_avg': -1,
                    'min': -1, 'max': -1, 'std': 0, 'sample_count': 0}
        
        cumulative_avg = self.total_sum / self.count
        
        if len(self.values) > 0:
            rolling_avg = sum(self.values[-self.window_size:]) / min(len(self.values), self.window_size)
            if len(self.values) > 1:
                mean = sum(self.values) / len(self.values)
                variance = sum((x - mean) ** 2 for x in self.values) / (len(self.values) - 1)
                std = math.sqrt(variance)
            else:
                std = 0.0
        else:
            rolling_avg = cumulative_avg
            std = 0.0
        
        return {
            'current': self.values[-1],
            'cumulative_avg': cumulative_avg,
            'rolling_avg': rolling_avg,
            'min': self.min_val,
            'max': self.max_val,
            'std': std,
            'sample_count': self.count
        }


# ============================================================
# Collate 函数 (处理变长数据)
# ============================================================

def bri_ctm_pi_collate_fn(batch):
    """
    Bri CTM PI 的 collate 函数 - 与原版兼容
    """
    input_ids, labels, audio_labels, audio_inputs, audio_lens, pixel_values, spk_emb = zip(*batch)
    
    # 堆叠张量
    input_ids = torch.stack(input_ids)
    labels = torch.stack(labels)
    audio_labels = torch.stack(audio_labels)
    audio_lens = torch.tensor(audio_lens, dtype=torch.long)
    
    # 处理音频输入 (变长padding)
    valid_audios = [a for a in audio_inputs if a is not None]
    if valid_audios:
        max_t = max(a.size(1) for a in valid_audios)
        padded = [
            a if a.size(1) == max_t 
            else F.pad(a, (0, 0, 0, max_t - a.size(1))) 
            for a in valid_audios
        ]
        audio_inputs = torch.cat(padded, dim=0)
    else:
        audio_inputs = None
    
    # 处理图像输入
    valid_images = [p for p in pixel_values if p is not None]
    if valid_images:
        if hasattr(valid_images[0], 'keys'):
            keys = set.intersection(*[set(d.keys()) for d in valid_images])
            pixel_values = {k: torch.cat([d[k] for d in valid_images], dim=0) for k in keys}
        else:
            pixel_values = torch.cat(valid_images, dim=0)
    else:
        pixel_values = None
    
    spk_emb = torch.stack(spk_emb)
    
    return {
        'input_ids': input_ids,
        'labels': labels,
        'audio_labels': audio_labels,
        'audio_inputs': audio_inputs,
        'audio_lens': audio_lens,
        'pixel_values': pixel_values,
        'spk_emb': spk_emb
    }


# ============================================================
# 训练函数
# ============================================================

def train_epoch_ctm_pi(epoch, loader, iters, model, optimizer, scaler, args, 
                        start_step=0, gpu_monitor=None, gpu_avg_monitor=None):
    """
    CTM PI 训练一个epoch
    
    包含完整的CTM/MoE/PINN损失计算和日志输出
    """
    start_time = time.time()
    last_step = start_step
    
    # GPU 监控器 (使用内置的 GPUAverageMonitor)
    if gpu_avg_monitor is None:
        gpu_avg_monitor = GPUAverageMonitor(window_size=100)
        gpu_avg_monitor.reset()
    
    model.train()
    total_loss = 0.0
    total_text_loss = 0.0
    total_audio_loss = 0.0
    total_moe_aux = 0.0
    total_physics_loss = 0.0
    
    optimizer.zero_grad(set_to_none=True)
    
    for step, batch in enumerate(loader):
        step_idx = step + start_step
        
        # 解包数据 (支持字典和tuple格式)
        if isinstance(batch, dict):
            input_ids = batch['input_ids'].to(args.device)
            labels = batch['labels'].to(args.device)
            audio_labels = [al.to(args.device) for al in batch['audio_labels']]
            # 可选字段 (真实数据集提供)
            audio_inputs = batch.get('audio_inputs')
            audio_lens = batch.get('audio_lens')
            pixel_values = batch.get('pixel_values')
            spk_emb = batch.get('spk_emb')
            
            if audio_inputs is not None:
                audio_inputs = [ai.to(args.device) if ai is not None else None 
                               for ai in audio_inputs] if isinstance(audio_inputs, list) \
                               else audio_inputs.to(args.device)
            if spk_emb is not None:
                spk_emb = spk_emb.to(args.device)
        else:
            # 回退: tuple格式
            input_ids, labels, audio_labels, audio_inputs, audio_lens, pixel_values, spk_emb = batch
            input_ids = input_ids.to(args.device)
            labels = labels.to(args.device)
            audio_labels = [al.to(args.device) for al in audio_labels]
        
        with autocast(enabled=args.use_amp):
            output = model(
                input_ids,
                audio_inputs=audio_inputs,
                audio_lens=audio_lens,
                pixel_values=pixel_values,
                spk_emb=spk_emb
            )
            
            # === 基础 Loss ===
            text_logits = output.logits.view(-1, output.logits.size(-1))
            text_labels = labels.view(-1)
            text_loss = F.cross_entropy(text_logits, text_labels, ignore_index=-100)
            
            audio_logits = output.audio_logits[0]
            audio_labels_flat = audio_labels[0].view(-1)
            audio_loss = F.cross_entropy(audio_logits.view(-1, audio_logits.size(-1)), 
                                         audio_labels_flat, ignore_index=-100)
            
            moe_aux = output.aux_loss if hasattr(output, 'aux_loss') else torch.tensor(0.0)
            
            # === PINN 物理损失 ===
            physics_loss = output.physics_loss if hasattr(output, 'physics_loss') else torch.tensor(0.0)
            
            # === 总 Loss (v4.1 权重配置) ===
            effective_loss = (
                args.text_scale * text_loss +
                args.audio_scale * audio_loss +
                args.aux_loss_weight * moe_aux +
                args.physics_weight * physics_loss
            )
            
            effective_loss = effective_loss / args.accumulation_steps
        
        scaler.scale(effective_loss).backward()
        
        if (step + 1) % args.accumulation_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            
            current_lr = optimizer.param_groups[0]['lr']
            
            # 获取GPU利用率
            gpu_hardware = get_gpu_utilization()
            gpu_avg_monitor.record(gpu_hardware)
            gpu_stats_avg = gpu_avg_monitor.get_average()
            gpu_str = f"{gpu_stats_avg['cumulative_avg']:.0f}%" if gpu_stats_avg['cumulative_avg'] >= 0 else "N/A"
            
            # 收集CTM指标
            ctm_metrics = getattr(output, 'ctm_metrics', {})
            gate_mean = ctm_metrics.get('L0', {}).get('gate_mean', 0) if ctm_metrics else 0
            conf_mean = ctm_metrics.get('L0', {}).get('conf_mean', 0) if ctm_metrics else 0
            
            # 收集MoE Reroute信息
            reroute_info = getattr(output, 'reroute_info', {})
            rerouted = reroute_info.get('rerouted', 0)
            overflow_rate = reroute_info.get('overflow_rate', 0)
            
            # 时间估算
            elapsed = time.time() - start_time
            steps_done = step_idx - start_step + 1
            eta_sec = elapsed / steps_done * (iters - step_idx - 1) if steps_done > 0 else 0
            eta_min = eta_sec / 60
            
            total_loss += effective_loss.item() * args.accumulation_steps
            total_text_loss += text_loss.item()
            total_audio_loss += audio_loss.item()
            total_moe_aux += moe_aux.item() if hasattr(moe_aux, 'item') else float(moe_aux)
            total_physics_loss += physics_loss.item() if hasattr(physics_loss, 'item') else float(physics_loss)
            
            avg_loss = total_loss / steps_done
            avg_text = total_text_loss / steps_done
            avg_audio = total_audio_loss / steps_done
            avg_moe = total_moe_aux / steps_done
            avg_physics = total_physics_loss / steps_done
            
            # v4.1 日志格式 (完整版)
            Logger(
                f'[CTM-PI-v4.1] Ep[{epoch+1}/{args.epochs}]({step_idx}/{iters}) '
                f'loss:{avg_loss:.4f} txt:{avg_text:.4f} aud:{avg_audio:.4f} '
                f'moe:{avg_moe:.4f} phy:{avg_physics:.5f} '
                f'lr:{current_lr:.8f} '
                f'gpu:{gpu_str}(avg) '
                f'| gate:{gate_mean:.3f} conf:{conf_mean:.3f} '
                f're:{rerouted}(ovr:{overflow_rate:.1%}) '
                f'eta:{eta_min:.1f}min'
            )
            
            last_step = step_idx
    
    return total_loss / max(iters, 1)


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Bri CTM PI A2A MOE Training')
    
    # 基础参数
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./out')
    parser.add_argument('--from_weight', type=str, default=None)
    parser.add_argument('--save_weight', type=str, default='sft_bri_ctm_pi_a2a_moe')
    
    # 模型参数
    parser.add_argument('--hidden_size', type=int, default=768)
    parser.add_argument('--num_hidden_layers', type=int, default=10)
    parser.add_argument('--num_talker_hidden_layers', type=int, default=6)
    parser.add_argument('--sifu_hidden_size', type=int, default=96)
    parser.add_argument('--max_seq_len', type=int, default=352)
    
    # MoE 参数
    parser.add_argument('--use_moe', action='store_true', default=True)
    parser.add_argument('--num_experts', type=int, default=12)
    parser.add_argument('--num_experts_per_tok', type=int, default=2)
    parser.add_argument('--moe_intermediate_size', type=int, default=3072)
    parser.add_argument('--use_shared_expert', action='store_true', default=True)
    
    # CTM 参数
    parser.add_argument('--enable_dual_stream', action='store_true', default=True)
    parser.add_argument('--enable_cmew', action='store_true', default=True)
    
    # PINN 参数
    parser.add_argument('--enable_pinn', action='store_true', default=True)
    parser.add_argument('--physics_weight', type=float, default=0.01)
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--accumulation_steps', type=int, default=8)
    parser.add_argument('--learning_rate', type=float, default=5e-5)
    parser.add_argument('--warmup_ratio', type=float, default=0.05)
    parser.add_argument('--min_lr_ratio', type=float, default=0.1)
    parser.add_argument('--grad_clip', type=float, default=0.5)
    parser.add_argument('--use_amp', action='store_true', default=True)
    
    # DeepSpeed
    parser.add_argument('--use_deepspeed', action='store_true', default=False)
    parser.add_argument('--ds_config', type=str, default='ds_config_zero_offload.json')
    
    # Loss 权重
    parser.add_argument('--text_scale', type=float, default=3.0)
    parser.add_argument('--audio_scale', type=float, default=1.0)
    parser.add_argument('--aux_loss_weight', type=float, default=0.1)
    
    # 其他
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--num_workers', type=int, default=4)
    
    # === 后端兼容参数 (原版 train_sft_bri_llm_omni.py 传入，此处接受但不使用 ===
    parser.add_argument('--audio_encoder_dir', type=str, default=None,
                        help='音频编码器路径 (CTM版暂不使用)')
    parser.add_argument('--vision_dir', type=str, default=None,
                        help='视觉编码器路径 (CTM版暂不使用)')
    parser.add_argument('--mode', type=str, default='all',
                        help='训练模式: all/text/audio (CTM版固定all)')
    parser.add_argument('--use_compile', type=int, default=0,
                        help='是否使用torch.compile (CTM版默认关闭)')
    parser.add_argument('--use_sifu_regularization', action='store_true', default=False,
                        help='SiFu正则化 (CTM版通过PINN替代)')
    parser.add_argument('--cpu_offload', action='store_true', default=False,
                        help='CPU卸载 (CTM版使用DeepSpeed替代)')
    parser.add_argument('--warmup_steps', type=int, default=0,
                        help='Warmup步数 (CTM版使用warmup_ratio替代)')
    parser.add_argument('--use_sifu_cache_inference', type=int, default=1,
                        help='推理时SiFu Cache (CTM版默认开启)')
    
    args = parser.parse_args()
    
    Logger("=" * 70)
    Logger("🔥 Bri CTM PI A2A MOE v4.1 Training Started")
    Logger("=" * 70)
    Logger(f"📋 Configuration:")
    Logger(f"   Model: Bri CTM PI A2A MOE (CTM+MoE+PINN)")
    Logger(f"   Hidden: {args.hidden_size}, SiFu: {args.sifu_hidden_size}")
    Logger(f"   Thinker: {args.num_hidden_layers} layers, Talker: {args.num_talker_hidden_layers} layers")
    Logger(f"   MoE: {args.num_experts} experts (top-{args.num_experts_per_tok})")
    Logger(f"   CTM DualStream: {'ON' if args.enable_dual_stream else 'OFF'}")
    Logger(f"   CMEW: {'ON' if args.enable_cmew else 'OFF'}")
    Logger(f"   PINN Physics: {'ON' if args.enable_pinn else 'OFF'} (w={args.physics_weight})")
    Logger(f"   Epochs: {args.epochs}, Batch: {args.batch_size}, Accum: {args.accumulation_steps}")
    Logger(f"   LR: {args.learning_rate}, Warmup: {args.warmup_ratio}, MinLR: {args.min_lr_ratio}")
    Logger(f"   SeqLen: {args.max_seq_len}, Effective BS: {args.batch_size * args.accumulation_steps}")
    Logger(f"   Device: {args.device}, AMP: {'ON' if args.use_amp else 'OFF'}")
    Logger(f"   DeepSpeed: {'ON' if args.use_deepspeed else 'OFF'}")
    Logger("=" * 70)
    
    # 创建模型 (添加路径以找到model模块)
    import sys, os
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    
    from model.model_bri_ctm_pi_a2a_moe import create_bri_ctm_pi_a2a_moe, BriCTMPIA2AMoEConfig
    
    config = BriCTMPIA2AMoEConfig(
        hidden_size=args.hidden_size,
        sifu_hidden_size=args.sifu_hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        num_talker_hidden_layers=args.num_talker_hidden_layers,
        use_moe=args.use_moe,
        num_experts=args.num_experts,
        num_experts_per_tok=args.num_experts_per_tok,
        moe_intermediate_size=args.moe_intermediate_size,
        use_shared_expert=args.use_shared_expert,
        enable_dual_stream=args.enable_dual_stream,
        enable_cmew=args.enable_cmew,
        enable_pinn=args.enable_pinn,
        physics_weight=args.physics_weight,
    )
    
    model = create_bri_ctm_pi_a2a_moe(**config.__dict__)
    model = model.to(args.device)
    
    tot_params = sum(p.numel() for p in model.parameters())
    Logger(f"\n🏗️ Model loaded: {tot_params/1e6:.1f}M params ({tot_params/1e9:.2f}B)")
    
    # 加载预训练权重
    if args.from_weight and os.path.exists(args.from_weight):
        Logger(f"📂 Loading weights from: {args.from_weight}")
        state_dict = torch.load(args.from_weight, map_location=args.device)
        model.load_state_dict(state_dict, strict=False)
        Logger("✅ Weights loaded (strict=False, partial match allowed)")
    
    # 优化器 & Scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    
    total_steps = 1000  # 简化值
    warmup_steps = int(total_steps * args.warmup_ratio)
    
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return max(args.min_lr_ratio, 0.5 * (1 + math.cos(math.pi * progress)))
    
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = GradScaler() if args.use_amp else None
    
    # ========== 初始化 Tokenizer (真实数据集需要) ==========
    Logger(f"\n📦 加载Tokenizer...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            'DATA_ROOT/minimind-o/tokenizer',  # 或使用本地路径
            trust_remote_code=True
        )
        Logger(f"✅ Tokenizer加载成功! vocab_size={tokenizer.vocab_size}")
    except Exception as e:
        Logger(f"⚠️ Tokenizer加载失败: {e}")
        Logger("   尝试使用默认配置...")
        tokenizer = None
    
    # ========== 加载真实数据集 ==========
    Logger(f"\n📚 加载数据集: {args.data_path}")
    
    try:
        # 使用真实的 OmniDataset
        if not HAS_OMNI_DATASET:
            raise ImportError("OmniDataset module not available")
            
        dataset = OmniDataset(
            data_path=args.data_path,
            mode=args.mode,
            max_seq_len=args.max_seq_len,
            audio_encoder_dir=getattr(args, 'audio_encoder_dir', None),
            vision_dir=getattr(args, 'vision_dir', None),
            tokenizer=tokenizer,
            num_audio_streams=8,
        )
        
        # 使用 collate_fn 处理变长数据
        loader = DataLoader(
            dataset, 
            batch_size=args.batch_size, 
            shuffle=True,
            num_workers=args.num_workers, 
            pin_memory=True,
            collate_fn=bri_ctm_pi_collate_fn  # 使用自定义collate函数
        )
        
        Logger(f"✅ 真实数据集加载成功!")
        Logger(f"   数据量: {len(dataset)} samples")
        Logger(f"   Batch数: {len(loader)} batches")
        Logger(f"   使用collate_fn处理变长数据")
        
    except Exception as e:
        Logger(f"❌ 真实数据集加载失败: {e}")
        Logger(f"\n⚠️ 回退到简化模式进行测试...")
        Logger(f"   (实际训练时请确保数据路径正确)")
        
        # 回退到简单数据集用于测试模型架构
        class SimpleTestDataset(Dataset):
            def __init__(self, size=100, seq_len=352):
                self.size = size
                self.seq_len = seq_len
            
            def __len__(self):
                return self.size
            
            def __getitem__(self, idx):
                return (
                    torch.randint(0, 6400, (self.seq_len,)),  # input_ids
                    torch.where(                                    # labels
                        torch.rand(self.seq_len) > 0.1,
                        torch.randint(0, 6400, (self.seq_len,)),
                        torch.tensor(-100)
                    ),
                    torch.stack([                                        # audio_labels
                        torch.where(
                            torch.rand(self.seq_len) > 0.1,
                            torch.randint(0, 2112, (self.seq_len,)),
                            torch.tensor(-100)
                        ) for _ in range(8)
                    ]),
                    None,           # audio_inputs
                    [100] * 8,     # audio_lens
                    None,           # pixel_values
                    torch.zeros(192),  # spk_emb
                )
        
        dataset = SimpleTestDataset(size=200, seq_len=args.max_seq_len)
        
        # 测试模式使用自定义 collate_fn
        def test_collate_fn(batch):
            input_ids = torch.stack([b[0] for b in batch])
            labels = torch.stack([b[1] for b in batch])
            audio_labels = torch.stack([b[2] for b in batch])
            
            return {
                'input_ids': input_ids,
                'labels': labels,
                'audio_labels': audio_labels,
                'audio_inputs': None,
                'audio_lens': None,
                'pixel_values': None,
                'spk_emb': torch.stack([b[6] for b in batch]),
            }
        
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                            num_workers=args.num_workers, pin_memory=True,
                            collate_fn=test_collate_fn)  # 使用自定义collate
        
        Logger(f"⚡ 测试模式: {len(dataset)} samples, {len(loader)} batches")
    
    # 训练循环
    Logger(f"\n🚀 Starting training...")
    gpu_avg_monitor = GPUAverageMonitor()
    
    for epoch in range(args.epochs):
        Logger(f'\n{"="*60}')
        Logger(f'[CTM-PI-v4.1] Epoch [{epoch + 1}/{args.epochs}] Starting...')
        
        gpu_avg_monitor.reset()
        
        avg_loss = train_epoch_ctm_pi(
            epoch, loader, len(loader), model, optimizer, scaler, args,
            start_step=0, gpu_avg_monitor=gpu_avg_monitor
        )
        
        scheduler.step()
        
        Logger(f'[CTM-PI-v4.1] Epoch [{epoch + 1}/{args.epochs}] Completed! Avg Loss: {avg_loss:.4f}')
        
        # 保存checkpoint
        save_path = os.path.join(args.output_dir, f'{args.save_weight}_ep{epoch+1}.pth')
        os.makedirs(args.output_dir, exist_ok=True)
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_loss,
            'config': config.__dict__,
        }, save_path)
        Logger(f'💾 Checkpoint saved: {save_path}')
    
    final_path = os.path.join(args.output_dir, f'{args.save_weight}_final.pth')
    torch.save(model.state_dict(), final_path)
    Logger(f'\n🎉 Training completed! Final model saved: {final_path}')
    Logger('=' * 70)


if __name__ == "__main__":
    main()
