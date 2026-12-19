#!/usr/bin/env python3
"""
CTM v4.1 专用训练脚本 - train_sft_ctm_bri_llm_omni_v41.py

基于 CTM_BriLLM_Deep_Fusion_v4.1.md 完整实现

核心特性:
- 12 Experts MoE + Enhanced Shared Expert (双层全宽+向量门控)
- Dual-Stream Temporal Encoder (双源时间编码)
- Context-Modulated Edge Weights (上下文感知边权重)
- Overflow Re-Routing (溢出重路由)
- 10 Thinker + 6 Talker layers
- sifu_hidden_size=96
- DeepSpeed ZeRO-Offload (必须)
- Gradient Checkpointing (必须)

参数量: ~1060M | 显存需求: ~8.4GB (bs=4, slen=352, GC+DS)
"""

import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import warnings
import os

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# ============================================================
# 🔧 CUDA版本不匹配修复 (必须在import torch之前!)
# 问题: 系统CUDA 12.4 vs PyTorch编译CUDA 12.8
# 解决: 允许DeepSpeed在CUDA版本不匹配时运行
# ============================================================
os.environ['DS_SKIP_CUDA_CHECK'] = '1'              # 跳过DeepSpeed CUDA版本检查
os.environ['DEEPSPEED_ADM_ALLOW_CUDA_MISMATCH'] = '1'  # 允许optimizer offload
os.environ['DEEPSPEED_ADM_CPU_MEMORY_EFFICIENT'] = '1'  # CPU内存高效模式
os.environ['TORCH_CUDA_ARCH_LIST'] = ''  # 禁用torch的CUDA arch检查
# 仅禁用需要nvcc编译的CUDA扩展，保留CPUAdam (只需g++)
os.environ['DS_BUILD_FUSED_ADAM'] = '0'
os.environ['DS_BUILD_FUSED_LAMB'] = '0'
os.environ['DS_BUILD_SPARSE_ATTN'] = '0'
os.environ['DS_BUILD_TRANSFORMER'] = '0'
os.environ['DS_BUILD_STOCHASTIC_TRANSFORMER'] = '0'
# 🔧 GPU显存碎片优化
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

import argparse
import math
import time
import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader, DistributedSampler
from contextlib import nullcontext

# ===== v4.1 模型导入 =====
from model.model_ctm_bri_llm_omni_v41 import (
    BriLLMOmniConfigV41,
    MiniMindDSBriLLMOmniV41,
    DSSiFuBlockV41,
    Logger as CTMLogger
)

from dataset.omni_dataset import OmniDataset
from trainer.trainer_utils import (
    get_lr, Logger, is_main_process, init_distributed_mode,
    setup_seed, log_model_params, SkipBatchSampler
)

warnings.filterwarnings('ignore')


def get_gpu_utilization():
    """获取GPU硬件利用率 (nvidia-smi)"""
    if not hasattr(get_gpu_utilization, '_cache'):
        get_gpu_utilization._cache = {'value': -1.0, 'timestamp': 0}
    
    now = time.time()
    if now - get_gpu_utilization._cache['timestamp'] < 2:
        return get_gpu_utilization._cache['value']
    
    try:
        import subprocess
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=2
        )
        if result.returncode == 0 and result.stdout.strip():
            value = float(result.stdout.strip())
            get_gpu_utilization._cache = {'value': value, 'timestamp': now}
            return value
        else:
            return -1.0
    except Exception:
        return -1.0


class GPUAverageMonitor:
    """GPU平均利用率监控器"""
    
    def __init__(self, window_size=100):
        self.window_size = window_size
        self.reset()
    
    def reset(self):
        self.values = []
        self.window_values = []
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
        
        self.window_values.append(value)
        if len(self.window_values) > self.window_size:
            self.window_values.pop(0)
    
    def get_average(self):
        if self.count == 0:
            return {'current': -1, 'cumulative_avg': -1, 'rolling_avg': -1,
                    'min': -1, 'max': -1, 'std': 0, 'sample_count': 0}
        
        cumulative_avg = self.total_sum / self.count
        
        if len(self.window_values) > 0:
            rolling_avg = sum(self.window_values) / len(self.window_values)
            if len(self.window_values) > 1:
                variance = sum((x - rolling_avg) ** 2 for x in self.window_values) / (len(self.window_values) - 1)
                std = math.sqrt(variance)
            else:
                std = 0.0
        else:
            rolling_avg = cumulative_avg
            std = 0.0
        
        return {
            'current': self.values[-1] if self.values else -1,
            'cumulative_avg': cumulative_avg,
            'rolling_avg': rolling_avg,
            'min': self.min_val if self.min_val != float('inf') else -1,
            'max': self.max_val if self.max_val != float('-inf') else -1,
            'std': std,
            'sample_count': self.count
        }


class GPUMonitor:
    """GPUMonitor (简化版, 用于接口兼容)"""
    def __init__(self, device):
        self.device = device
    
    def reset(self): pass
    
    def post_step(self):
        return {'cuda_efficiency': get_gpu_utilization()}


def train_epoch(epoch, loader, iters, model, optimizer, scaler, args,
                start_step=0, wandb=None, gpu_monitor=None, gpu_avg_monitor=None):
    """
    训练一个epoch - CTM v4.1 版本
    
    特殊处理:
    - MoE aux_loss 的正确加权
    - CTM组件的统计信息收集
    - Gradient Checkpointing集成
    """
    start_time = time.time()
    last_step = start_step
    
    if gpu_monitor is None:
        gpu_monitor = GPUMonitor(args.device)
        gpu_monitor.reset()

    if gpu_avg_monitor is None:
        gpu_avg_monitor = GPUAverageMonitor(window_size=100)
        gpu_avg_monitor.reset()

    model.train()
    
    # ===== v4.1: Gradient Checkpointing (如果启用) =====
    if getattr(args, 'use_grad_checkpoint', False):
        from torch.utils.checkpoint import checkpoint
        # 注意: DSSiFuBlockV41 已内部支持GC, 这里仅作为开关
        Logger("🔥 Gradient Checkpointing: ON (节省55-60%激活显存)")

    for step, batch in enumerate(loader):
        if step <= last_step:
            continue
        
        # 跳过无效batch (collate_fn可能返回None)
        if batch is None:
            continue

        # 数据准备 (添加None检查)
        input_ids = batch.get('input_ids')
        labels = batch.get('labels')
        
        # 跳过无效数据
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

        # 前向传播
        with autocast_context(args):
            outputs = model(
                input_ids=input_ids,
                labels=labels,
                audio_labels=audio_labels,
                audio_inputs=audio_inputs,
                audio_lens=audio_lens,
                position_ids=None  # 自动生成
            )
        
        loss = outputs['loss']
        text_loss = outputs.get('text_loss', loss)
        audio_loss = outputs.get('audio_loss', torch.tensor(0))
        aux_loss = outputs.get('aux_loss', None)
        
        # ===== 反向传播 + 优化 =====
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
            # 每隔accumulation_steps清一次显存碎片
            if step % args.accumulation_steps == 0:
                torch.cuda.empty_cache()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_val)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            current_lr = optimizer.param_groups[0]['lr']

        # ===== GPU 监控 =====
        gpu_hardware = get_gpu_utilization()
        gpu_avg_monitor.record(gpu_hardware)
        gpu_stats_avg = gpu_avg_monitor.get_average()
        gpu_display = gpu_stats_avg['cumulative_avg']
        gpu_str = f"{gpu_display:.0f}%" if gpu_display >= 0 else "N/A"
        gpu_current_str = f"{gpu_hardware:.0f}%" if gpu_hardware >= 0 else "N/A"
        gpu_min_str = f"{gpu_stats_avg['min']:.0f}%" if gpu_stats_avg['min'] >= 0 else "N/A"
        gpu_max_str = f"{gpu_stats_avg['max']:.0f}%" if gpu_stats_avg['max'] >= 0 else "N/A"
        gpu_std = gpu_stats_avg['std']

        # 时间估算
        elapsed = time.time() - start_time
        steps_done = step - start_step
        steps_left = iters - step
        eta_sec = (elapsed / max(steps_done, 1)) * max(steps_left, 0)
        eta_min = eta_sec / 60

        # 日志输出
        effective_loss = loss.item()
        text_loss_val = text_loss.item() if text_loss is not None else 0
        audio_loss_val = audio_loss.item() if audio_loss is not None else 0
        aux_loss_val = aux_loss.item() if aux_loss is not None else 0

        Logger(
            f'[CTM-v4.1] Epoch:[{epoch+1}/{args.epochs}]({step}/{iters}), '
            f'loss: {effective_loss:.4f}, '
            f'text: {text_loss_val:.4f}, '
            f'audio: {audio_loss_val:.4f}, '
            f'aux: {aux_loss_val:.4f}, '
            f'lr: {current_lr:.8f}, '
            f'gpu: {gpu_str} (avg), '
            f'cur: {gpu_current_str}, '
            f'min/max: {gpu_min_str}-{gpu_max_str}, '
            f'std: {gpu_std:.1f}, '
            f'epoch_time: {eta_min:.1f}min'
        )

        # 保存检查点
        save_steps = getattr(args, 'save_steps', 5000)
        if step % save_steps == 0 and is_main_process():
            ckp_path = os.path.join(args.save_dir, f'epoch{epoch+1}_step{step}.pth')
            state_dict = {
                'model': model.state_dict(),
                'step': step,
                'epoch': epoch,
                'config': vars(args),
            }
            if scaler is not None:
                state_dict['optimizer'] = optimizer.state_dict()
                state_dict['scaler'] = scaler.state_dict()
            torch.save(state_dict, ckp_path)


def autocast_context(args):
    """获取autocast上下文管理器"""
    use_amp = getattr(args, 'use_amp', True)
    dtype = getattr(args, 'amp_dtype', 'float16')
    
    if use_amp:
        if dtype == 'float16':
            return torch.cuda.amp.autocast(dtype=torch.float16)
        elif dtype == 'bfloat16':
            return torch.cuda.amp.autocast(dtype=torch.bfloat16)
    return nullcontext()


def main():
    parser = argparse.ArgumentParser(description="CTM v4.1 Training Script")
    
    # ===== 基础配置 =====
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--log_file', type=str, default='./training.log')
    parser.add_argument('--mode', type=str, default='all', choices=['all', 'text', 'audio'])
    parser.add_argument('--from_weight', type=str, default='')
    parser.add_argument('--save_weight', type=str, default='sft_model')
    parser.add_argument('--save_dir', type=str, default='DATA_ROOT/minimind-o/out/')
    
    # ===== v4.1 核心架构参数 =====
    parser.add_argument('--hidden_size', type=int, default=768)
    parser.add_argument('--sifu_hidden_size', type=int, default=96)          # v4.1: 96
    parser.add_argument('--num_hidden_layers', type=int, default=10)         # v4.1: 10
    parser.add_argument('--num_talker_hidden_layers', type=int, default=6)   # v4.1: 6
    parser.add_argument('--talker_hidden_size', type=int, default=768)
    parser.add_argument('--vocab_size', type=int, default=6400)
    parser.add_argument('--audio_vocab_size', type=int, default=2112)
    
    # ===== MoE 配置 (v4.1 增强) =====
    parser.add_argument('--use_moe', type=int, default=1, choices=[0, 1])
    parser.add_argument('--num_experts', type=int, default=12)              # v4.1: 12
    parser.add_argument('--num_experts_per_tok', type=int, default=2)
    parser.add_argument('--intermediate_size', type=int, default=3072)      # v4.1: 3072
    parser.add_argument('--use_shared_expert', type=int, default=1)
    parser.add_argument('--shared_expert_ratio', type=float, default=1.0)   # v4.1: 全宽
    parser.add_argument('--shared_expert_n_layers', type=int, default=2)     # v4.1: 双层
    parser.add_argument('--shared_expert_vector_gate', type=int, default=1)  # v4.1: 向量门控
    
    # 正则化系数
    parser.add_argument('--router_aux_loss_coef', type=float, default=2e-3)
    parser.add_argument('--balance_loss_coef', type=float, default=0.02)
    parser.add_argument('--diversity_loss_coef', type=float, default=5e-4)
    parser.add_argument('--aux_loss_weight', type=float, default=0.1)
    
    # 溢出重路由
    parser.add_argument('--capacity_factor', type=float, default=1.25)
    parser.add_argument('--enable_overflow_reroute', type=int, default=1)
    
    # Dual-Stream 配置
    parser.add_argument('--enable_dual_stream', type=int, default=1)
    parser.add_argument('--enable_cmew', type=int, default=1)
    
    # ===== 训练超参 (RTX 5070 12GB 优化) =====
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=4)                 # v4.1: 必须为4
    parser.add_argument('--max_seq_len', type=int, default=352)             # v4.1: 352或512
    parser.add_argument('--accumulation_steps', type=int, default=8)       # v4.1: eff_bs=32
    parser.add_argument('--learning_rate', type=float, default=5e-5)       # v4.1: MoE低LR
    parser.add_argument('--warmup_steps', type=int, default=500)
    parser.add_argument('--min_lr_ratio', type=float, default=0.1)
    parser.add_argument('--grad_clip', type=float, default=0.5)           # v4.1: 更强裁剪
    
    # ===== 显存优化 (必须!) =====
    parser.add_argument('--use_grad_checkpoint', type=int, default=1)      # **必须ON**
    parser.add_argument('--cpu_offload', type=int, default=0)
    parser.add_argument('--use_deepspeed', type=int, default=1)           # **必须ON**
    parser.add_argument('--deepspeed_config', type=str, 
                        default='ds_config_zero_offload.json')
    
    # ===== 推理优化 =====
    parser.add_argument('--use_sifu_cache_inference', type=int, default=1)
    parser.add_argument('--vectorized_audio_inject', type=int, default=1)
    
    # ===== 其他 =====
    parser.add_argument('--local_rank', type=int, default=-1, help=argparse.SUPPRESS)  # DeepSpeed launcher auto-adds
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--cache_dir', type=str, default='', 
                        help='音频预缓存目录 (使用CachedOmniDataset加速数据加载)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save_steps', type=int, default=5000)
    parser.add_argument('--use_amp', type=int, default=1)
    parser.add_argument('--amp_dtype', type=str, default='bfloat16')
    
    # ===== 编码器路径 (兼容原始训练脚本) =====
    parser.add_argument('--audio_encoder_dir', type=str, 
                        default='DATA_ROOT/minimind-o/model/SenseVoiceSmall',
                        help='音频encoder路径')
    parser.add_argument('--vision_dir', type=str,
                        default='DATA_ROOT/minimind-o/model/siglip2-base-p32-256-ve',
                        help='视觉模型路径')
    parser.add_argument('--use_compile', type=int, default=0, choices=[0, 1],
                        help='是否使用torch.compile (默认0=不使用)')

    args = parser.parse_args()

    # 设置随机种子
    setup_seed(args.seed)

    # 设备检测
    if torch.cuda.is_available():
        args.device = 'cuda'
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        Logger(f"✅ GPU: {gpu_name} ({gpu_mem:.1f}GB)")
    else:
        args.device = 'cpu'
        Logger("⚠️ CUDA不可用, 使用CPU训练 (极慢!)")

    # ===== 创建 v4.1 配置 =====
    config = BriLLMOmniConfigV41(
        hidden_size=args.hidden_size,
        sifu_hidden_size=args.sifu_hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        num_talker_hidden_layers=args.num_talker_hidden_layers,
        talker_hidden_size=args.talker_hidden_size,
        vocab_size=args.vocab_size,
        audio_vocab_size=args.audio_vocab_size,
        
        # MoE
        use_moe=(args.use_moe == 1),
        num_experts=args.num_experts,
        num_experts_per_tok=args.num_experts_per_tok,
        intermediate_size=args.intermediate_size,
        use_shared_expert=(args.use_shared_expert == 1),
        shared_expert_ratio=args.shared_expert_ratio,
        shared_expert_n_layers=args.shared_expert_n_layers,
        shared_expert_vector_gate=(args.shared_expert_vector_gate == 1),
        
        # 正则化
        router_aux_loss_coef=args.router_aux_loss_coef,
        balance_loss_coef=args.balance_loss_coef,
        diversity_loss_coef=args.diversity_loss_coef,
        aux_loss_weight=args.aux_loss_weight,
        
        # 溢出重路由
        capacity_factor=args.capacity_factor,
        enable_overflow_reroute=(args.enable_overflow_reroute == 1),
        
        # Dual-Stream
        enable_dual_stream=(args.enable_dual_stream == 1),
        enable_cmew=(args.enable_cmew == 1),
        
        # 训练超参
        batch_size=args.batch_size,
        accumulation_steps=args.accumulation_steps,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        max_seq_len=args.max_seq_len,
        use_grad_checkpoint=(args.use_grad_checkpoint == 1),
    )

    # ===== 创建模型 =====
    Logger("=" * 60)
    Logger("🚀 Creating CTM v4.1 Model...")
    Logger(f"   Hidden: {config.hidden_size}, SiFu: {config.sifu_hidden_size}")
    Logger(f"   Thinker: {config.num_hidden_layers}L, Talker: {config.num_talker_hidden_layers}L")
    Logger(f"   MoE: {config.num_experts} experts (top-{config.num_experts_per_tok})")
    Logger(f"   Shared Expert: Enhanced ({config.shared_expert_n_layers}L, ratio={config.shared_expert_ratio})")
    Logger(f"   Dual-Stream: {'ON' if config.enable_dual_stream else 'OFF'}")
    Logger(f"   CMEW: {'ON' if config.enable_cmew else 'OFF'}")
    Logger(f"   GC: {'ON' if config.use_grad_checkpoint else 'OFF'}")
    Logger(f"   DeepSpeed: {'ON' if args.use_deepspeed else 'OFF'}")
    Logger("=" * 60)

    model = MiniMindDSBriLLMOmniV41(
        config,
        enable_dual_stream=config.enable_dual_stream,
        enable_cmew=config.enable_cmew
    ).to(args.device)
    
    # 🔥 torch.compile 加速前向/反向传播 (提升GPU利用率关键!)
    # 暂时禁用: MoE模型graph break太多导致编译过慢
    # 后续可启用: torch.compile(model, mode='reduce-overhead')
    
    # 参数量统计
    info = model.get_model_info()
    log_model_params(model)
    Logger(f"\n📊 Model Info:")
    for k, v in info.items():
        Logger(f"   {k}: {v}")

    # 加载预训练权重
    if args.from_weight and os.path.exists(args.from_weight):
        Logger(f"\n📂 Loading pretrained weights from: {args.from_weight}")
        state_dict = torch.load(args.from_weight, map_location=args.device)
        
        # 加载兼容性处理 (v3.x → v4.1)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            Logger(f"⚠️ Missing keys ({len(missing)}): 可能是v4.1新增组件")
        if unexpected:
            Logger(f"⚠️ Unexpected keys ({len(unexpected)}): 可能是旧版结构")
        Logger("✅ Weights loaded (partial loading OK for new components)")
    else:
        Logger("\n⚠️ No pretrained weights, training from scratch")

    # ===== DeepSpeed 初始化 (如果启用) =====
    if args.use_deepspeed:
        _saved_cuda_version = torch.version.cuda
        torch.version.cuda = '12.4'
        
        import deepspeed.ops.op_builder as ds_op_builder
        _is_compatible_original = ds_op_builder.OpBuilder.is_compatible
        ds_op_builder.OpBuilder.is_compatible = lambda self, verbose=True: True
        
        import deepspeed
        torch.version.cuda = _saved_cuda_version
        Logger(f"\n🔧 Initializing DeepSpeed with config: {args.deepspeed_config}")
        Logger(f"   CUDA版本兼容模式已启用 (DEEPSPEED_ADM_ALLOW_CUDA_MISMATCH=1)")
        
        # 检测CUDA版本信息
        try:
            cuda_version = torch.version.cuda
            Logger(f"   PyTorch编译CUDA版本: {cuda_version}")
        except:
            pass
        
        ds_config = {
            "train_batch_size": args.batch_size * args.accumulation_steps,
            "train_micro_batch_size_per_gpu": args.batch_size,
            "gradient_accumulation_steps": args.accumulation_steps,
            
            "optimizer": {
                "type": "AdamW",
                "params": {
                    "lr": args.learning_rate,
                    "betas": [0.9, 0.95],
                    "eps": 1e-8,
                    "weight_decay": 0.01,
                }
            },
            
            "scheduler": {
                "type": "WarmupDecayLR",
                "params": {
                    "total_num_steps": 100000,
                    "warmup_num_steps": args.warmup_steps,
                    "warmup_min_lr": args.learning_rate * args.min_lr_ratio,
                    "warmup_max_lr": args.learning_rate,
                }
            },
            
            "bf16": {"enabled": True},
            
            "zero_optimization": {
                "stage": 2,
                "offload_optimizer": {"device": "cpu", "pin_memory": True},
                "offload_param": {"device": "cpu", "pin_memory": True},
                "overlap_comm": True,
                "contiguous_gradients": True,
                "reduce_bucket_size": 5e7,
                "allgather_bucket_size": 5e7,
                "round_robin_gradients": True,
                "sub_group_size": 1e9,
            },
            
            "zero_force_ds_cpu_optimizer": False,
            "gradient_clipping": args.grad_clip,
            "steps_per_print": 100,
            "wall_clock_breakdown": False,
            
            # 🔥 提升GPU利用率: 减少CPU-GPU同步开销
            "communication_data_type": "bf16",
            "prescale_gradients": False,
        }
        
        # 尝试初始化DeepSpeed (带异常处理)
        try:
            model_engine, optimizer, _, _ = deepspeed.initialize(
                model=model,
                model_parameters=model.parameters(),
                config_params=ds_config,
            )
            Logger("✅ DeepSpeed initialized successfully (ZeRO-2 + CPU Offload)")
            Logger("   显存优化: Optimizer States→CPU + Param Grads→CPU + FP16")
            model = model_engine
            scaler = None  # DeepSpeed自己管理AMP
            
        except Exception as e:
            Logger(f"⚠️ DeepSpeed初始化失败: {str(e)}")
            Logger("   回退到: 标准PyTorch + Gradient Checkpointing")
            
            # 回退: 纯PyTorch模式 (bf16混合精度, 不需要GradScaler)
            args.use_deepspeed = False
            optimizer = optim.AdamW(
                model.parameters(),
                lr=args.learning_rate,
                betas=(0.9, 0.95),
                eps=1e-8,
                weight_decay=0.01,
            )
            scaler = None  # bf16不需要GradScaler
            Logger("⚠️ 使用标准PyTorch + bf16混合精度训练 (Gradient Checkpointing仍启用)")
    else:
        # 标准PyTorch优化器 (bf16混合精度)
        optimizer = optim.AdamW(
            model.parameters(),
            lr=args.learning_rate,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=0.01,
        )
        scaler = None  # bf16不需要GradScaler

    # ===== 数据集 =====
    Logger(f"\n📂 Loading dataset from: {args.data_path}")
    
    # 初始化Tokenizer (OmniDataset必需参数)
    from transformers import AutoTokenizer
    tokenizer_path = 'DATA_ROOT/minimind-o/minimind-o-master/model'
    if not os.path.exists(os.path.join(tokenizer_path, 'tokenizer.json')):
        tokenizer_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'model')
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        Logger(f"   ✅ Tokenizer loaded from: {tokenizer_path}")
        Logger(f"      Vocab size: {len(tokenizer)}")
    except Exception as e:
        Logger(f"   ⚠️ Failed to load tokenizer: {e}")
        Logger("   Creating dummy tokenizer...")
        # 创建一个简单的dummy tokenizer (仅用于数据集加载)
        class DummyTokenizer:
            def __len__(self):
                return 6400  # vocab_size
            def __call__(self, *args, **kwargs):
                return {'input_ids': [[0]]}
            def batch_decode(self, *args, **kwargs):
                return ['']
            def decode(self, *args, **kwargs):
                return ''
        tokenizer = DummyTokenizer()
    
    if args.cache_dir and os.path.isdir(os.path.join(args.cache_dir, 'audio_cache')):
        from dataset.cached_omni_dataset import CachedOmniDataset
        Logger(f"使用音频预缓存模式: {args.cache_dir}")
        dataset = CachedOmniDataset(
            data_path=args.data_path,
            tokenizer=tokenizer,
            cache_dir=args.cache_dir,
            max_length=args.max_seq_len,
        )
    else:
        dataset = OmniDataset(
            data_path=args.data_path,
            tokenizer=tokenizer,
            max_length=args.max_seq_len,
        )
    
    # 创建DataLoader
    from torch.utils.data import RandomSampler, SequentialSampler
    
    def collate_fn(batch):
        """
        Collate函数 - OmniDataset返回7元组:
        (input_ids, text_labels, audio_labels, audio_inputs, audio_len, pixel_values, spk_emb)
        """
        valid_batch = [item for item in batch if item is not None]
        if len(valid_batch) == 0:
            return None
        
        input_ids, labels, audio_labels, audio_inputs, audio_lens, pixel_values, spk_emb = zip(*valid_batch)
        
        input_ids = torch.stack(input_ids)
        labels = torch.stack(labels)
        audio_labels = torch.stack(audio_labels)
        audio_lens = torch.tensor(audio_lens, dtype=torch.long)
        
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
    
    sampler = RandomSampler(dataset) if True else SequentialSampler(dataset)
    batch_sampler = SkipBatchSampler(sampler, batch_size=args.batch_size)
    
    loader = DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        prefetch_factor=4,
        drop_last=False,
        collate_fn=collate_fn,
        persistent_workers=True if args.num_workers > 0 else False,
    )
    
    Logger(f"✅ Dataset loaded: {len(dataset)} samples")

    # ===== 训练循环 =====
    Logger(f"\n{'='*60}")
    Logger(f"🚀 Starting CTM v4.1 Training")
    Logger(f"   Epochs: {args.epochs}")
    Logger(f"   Batch size: {args.batch_size} × {args.accumulation_steps} accum = {args.batch_size * args.accumulation_steps} eff")
    Logger(f"   Max seq len: {args.max_seq_len}")
    Logger(f"   Learning rate: {args.learning_rate}")
    Logger(f"   Warmup steps: {args.warmup_steps}")
    Logger(f"   Grad clip: {args.grad_clip}")
    Logger(f"{'='*60}\n")

    for epoch in range(args.epochs):
        Logger(f'[CTM-v4.1] Epoch [{epoch + 1}/{args.epochs}]: Training started')
        
        gpu_monitor = GPUMonitor(args.device)
        gpu_avg_monitor = GPUAverageMonitor(window_size=100)
        
        train_epoch(epoch, loader, len(loader), model, optimizer, scaler, args,
                   wandb=None, gpu_monitor=gpu_monitor, gpu_avg_monitor=gpu_avg_monitor)
        
        # 保存epoch检查点
        if is_main_process():
            epoch_path = os.path.join(args.save_dir, f'{args.save_weight}_epoch{epoch+1}.pth')
            state_dict = {
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict() if not args.use_deepspeed else None,
                'scaler': scaler.state_dict() if scaler else None,
                'epoch': epoch,
                'config': vars(args),
            }
            torch.save(state_dict, epoch_path)
            Logger(f'\n💾 Checkpoint saved: {epoch_path}')

    Logger(f"\n🎉 Training completed! Total {args.epochs} epochs.")
    Logger(f"📂 Model saved to: {os.path.join(args.save_dir, args.save_weight)}")


if __name__ == "__main__":
    main()
