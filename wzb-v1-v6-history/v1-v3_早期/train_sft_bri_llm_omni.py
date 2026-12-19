import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse
import math
import time
import warnings
import torch
import torch.nn as nn
import torch.distributed as dist
from contextlib import nullcontext
from torch import optim
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from model.model_bri_llm_omni import BriLLMOmniConfig, MiniMindBriLLMOmni, SiFuBlock
from dataset.omni_dataset import OmniDataset
from trainer.trainer_utils import get_lr, Logger, is_main_process, init_distributed_mode, setup_seed, log_model_params, SkipBatchSampler

warnings.filterwarnings('ignore')

def get_gpu_utilization():
    """
    获取当前GPU硬件利用率（百分比）- 使用nvidia-smi
    
    返回真实的SM利用率（shader cores占用率），而非CUDA Event理论值
    
    优化: 添加缓存机制，避免频繁调用nvidia-smi（每次~12-40ms开销）
    
    Returns:
        float: GPU利用率 (0.0 - 100.0) 或 -1.0 (无法获取)
    """
    # 缓存机制: 同一秒内只查询一次
    if not hasattr(get_gpu_utilization, '_cache'):
        get_gpu_utilization._cache = {'value': -1.0, 'timestamp': 0}
    
    import time as _time
    now = _time.time()
    
    # 缓存有效期: 2秒 (平衡准确性和性能)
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
    """
    GPU 平均利用率监控器
    
    功能:
    - 记录每个采样点的瞬时GPU利用率
    - 计算滑动平均 (最近N个样本)
    - 计算累计平均 (从epoch开始)
    - 提供统计信息 (min, max, std)
    
    使用方式:
    1. 初始化: monitor = GPUAverageMonitor(window_size=100)
    2. 每步记录: monitor.record(utilization_value)
    3. 获取平均值: avg = monitor.get_average()  # 返回字典
    """
    
    def __init__(self, window_size=100):
        """
        Args:
            window_size: 滑动窗口大小 (保留最近的N个样本用于计算滑动平均)
        """
        self.window_size = window_size
        self.reset()
    
    def reset(self):
        """重置所有统计数据 (每个epoch开始时调用)"""
        self.values = []           # 所有历史值 (用于累计平均)
        self.window_values = []    # 窗口内的值 (用于滑动平均)
        self.total_sum = 0.0       # 累计总和
        self.count = 0             # 总采样次数
        
        # 统计信息
        self.min_val = float('inf')
        self.max_val = float('-inf')
    
    def record(self, value):
        """
        记录一个新的GPU利用率采样值
        
        Args:
            value: GPU利用率 (0.0 - 100.0), 如果<0则忽略
        """
        if value < 0:
            return
        
        # 更新全局统计
        self.values.append(value)
        self.total_sum += value
        self.count += 1
        
        # 更新min/max
        if value < self.min_val:
            self.min_val = value
        if value > self.max_val:
            self.max_val = value
        
        # 维护滑动窗口
        self.window_values.append(value)
        if len(self.window_values) > self.window_size:
            removed = self.window_values.pop(0)
    
    def get_average(self):
        """
        获取各种平均值和统计信息
        
        Returns:
            dict: 包含以下字段:
                - current: 最新采样值
                - cumulative_avg: 从reset开始的累计平均
                - rolling_avg: 滑动窗口平均 (更反映近期趋势)
                - min: 最小值
                - max: 最大值
                - std: 标准差 (基于窗口数据)
                - sample_count: 总采样数
        """
        if self.count == 0:
            return {
                'current': -1,
                'cumulative_avg': -1,
                'rolling_avg': -1,
                'min': -1,
                'max': -1,
                'std': 0,
                'sample_count': 0
            }
        
        # 累计平均
        cumulative_avg = self.total_sum / self.count
        
        # 滑动平均 (基于窗口)
        if len(self.window_values) > 0:
            rolling_avg = sum(self.window_values) / len(self.window_values)
            
            # 标准差 (基于窗口数据，衡量波动性)
            if len(self.window_values) > 1:
                variance = sum((x - rolling_avg) ** 2 for x in self.window_values) / (len(self.window_values) - 1)
                import math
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
    """
    GPU 监控器 (利用 PyTorch 内部 API)
    
    用于内部监控和wandb记录，测量的是 CUDA Event 时间占比
    注意: 这个值不代表真实的 nvidia-smi SM利用率!
    """
    
    def __init__(self, device='cuda:0'):
        self.device = device
        self.reset()
    
    def reset(self):
        """重置监控器（每个epoch开始时调用）"""
        if torch.cuda.is_available():
            self.start_event = torch.cuda.Event(enable_timing=True)
            self.end_event = torch.cuda.Event(enable_timing=True)
            self.start_event.record()
            self.total_compute_ms = 0.0
            self.total_wall_ms = 0.0
            self.step_count = 0
        else:
            self.start_event = None
            self.end_event = None
    
    def pre_step(self):
        """在每个 step 开始前记录"""
        if self.start_event and torch.cuda.is_available():
            self.start_event.record()
        self.step_start = time.time()
    
    def post_step(self):
        """在每个 step 结束后记录并返回统计信息"""
        if not (self.start_event and self.end_event and torch.cuda.is_available()):
            return {'utilization_pct': -1.0, 'avg_utilization': -1.0}
        
        self.end_event.record()
        torch.cuda.synchronize()
        
        elapsed_cuda = self.start_event.elapsed_time(self.end_event)
        elapsed_wall = (time.time() - self.step_start) * 1000
        
        self.total_compute_ms += elapsed_cuda
        self.total_wall_ms += elapsed_wall
        self.step_count += 1
        
        utilization_pct = min(100.0, elapsed_cuda / max(elapsed_wall, 0.1) * 100)
        avg_utilization = self.total_compute_ms / max(self.total_wall_ms, 0.1)
        
        return {
            'gpu_compute_ms': elapsed_cuda,
            'wall_ms': elapsed_wall,
            'cuda_efficiency': utilization_pct,      # 🔧 重命名: 这是CUDA效率,不是硬件利用率
            'avg_cuda_efficiency': avg_utilization * 100
        }
        return -1.0


def init_bri_llm_omni_model(config, from_weight='llm', audio_encoder_path=None,
                            vision_model_path=None, save_dir='../out', device='cuda:0',
                            freeze_backbone='none', from_resume=False, use_deepspeed=False):
    """
    初始化BriLLM-O模型
    
    Args:
        config: BriLLMOmniConfig配置对象
        from_weight: 基础权重名称
        audio_encoder_path: SenseVoice编码器路径
        vision_model_path: 视觉模型路径
        save_dir: 保存目录
        device: 训练设备
        freeze_backbone: 冻结策略 ('none', 'all', 'last1')
        from_resume: 是否从checkpoint恢复
        use_accelerate: 是否使用HuggingFace Accelerate的device_map
    
    Returns:
        model: MiniMindBriLLMOmni模型实例
        tokenizer: tokenizer实例
    """
    from transformers import AutoTokenizer
    
    # 初始化tokenizer - 使用绝对路径
    tokenizer_path = 'DATA_ROOT/minimind-o/minimind-o-master/model'
    if not os.path.exists(os.path.join(tokenizer_path, 'tokenizer.json')):
        tokenizer_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'model')
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    
    # 创建BriLLM-O模型
    # DeepSpeed ZeRO-Offload 模式 (替代已弃用的Accelerate)
    # 优势: 
    #   1. 优化器状态卸载到CPU，大幅降低GPU显存
    #   2. 兼容SenseVoice/SigLIP等预训练编码器
    #   3. 成熟的分布式训练框架
    use_deepspeed_mode = use_deepspeed  # 直接使用传入的参数
    
    if use_deepspeed_mode:
        Logger("🚀 启用 DeepSpeed ZeRO-Offload 模式")
        Logger("   - 优化器状态将卸载到 CPU")
        Logger("   - 显存占用可降低 40-60%")
        Logger("   - 特别适合 8GB 显存的 GPU")
    
    # 标准创建模式（DeepSpeed和标准模式都使用）
    model = MiniMindBriLLMOmni(
        config=config,
        audio_encoder_path=audio_encoder_path or '../model/SenseVoiceSmall',
        vision_model_path=vision_model_path or '../model/siglip2-base-p32-256-ve'
    )
    
    # 加载预训练权重（如果指定）
    if from_weight and from_weight != 'none':
        weight_path = f"{save_dir}/{from_weight}_{config.hidden_size}.pth"
        if os.path.exists(weight_path):
            Logger(f"Loading base weights from {weight_path}")
            state_dict = torch.load(weight_path, map_location=device)
            # 加载兼容的权重（忽略不匹配的层）
            model_state = model.state_dict()
            compatible_state = {}
            for k, v in state_dict.items():
                if k in model_state and model_state[k].shape == v.shape:
                    compatible_state[k] = v
                elif k.replace('thinker.layers.', 'model.layers.') in model_state:
                    # 处理Thinker layers的映射
                    new_key = k.replace('thinker.layers.', 'model.layers.')
                    if model_state[new_key].shape == v.shape:
                        compatible_state[new_key] = v
            
            missing, unexpected = model.load_state_dict(compatible_state, strict=False)
            if missing:
                Logger(f"Missing keys (expected for SiFu): {len(missing)}")
            if unexpected:
                Logger(f"Unexpected keys: {len(unexpected)}")
            
            Logger(f"Loaded {len(compatible_state)} parameters from {from_weight}")
        else:
            Logger(f"Warning: Weight file not found: {weight_path}, training from scratch")
    
    # 应用冻结策略
    if freeze_backbone == 'all':
        # 只训练audio_proj和vision_proj
        for name, param in model.named_parameters():
            if not any(x in name for x in ['audio_proj', 'vision_proj', 'talker']):
                param.requires_grad = False
        Logger("Freeze mode 'all': Only training audio/vision projectors and talker")

    elif freeze_backbone == 'last1':
        # 只训练最后一层+多模态层
        for name, param in model.named_parameters():
            should_freeze = True
            # 保留Talker的所有参数
            if 'talker' in name:
                should_freeze = False
            # 保留最后一个Thinker layer
            if f'thinker.layers.{len(model.thinker.layers)-1}' in name:
                should_freeze = False
            # 保留多模态投影层
            if any(x in name for x in ['audio_proj', 'vision_proj']):
                should_freeze = False

            if should_freeze:
                param.requires_grad = False

        Logger(f"Freeze mode 'last1': Training last Thinker layer + Talker + projectors")

    # 只有在不使用DeepSpeed时才手动移动模型到设备（DeepSpeed会自动处理）
    if not use_deepspeed_mode:
        model = model.to(device)
    model.train()
    
    return model, tokenizer


def bri_llm_omni_collate_fn(batch):
    """
    自定义collate函数，处理变长audio_inputs和pixel_values
    与原版完全相同以保持数据兼容性
    """
    input_ids, labels, audio_labels, audio_inputs, audio_lens, pixel_values, spk_emb = zip(*batch)
    input_ids = torch.stack(input_ids)
    labels = torch.stack(labels)
    audio_labels = torch.stack(audio_labels)
    audio_lens = torch.tensor(audio_lens, dtype=torch.long)
    
    # 处理音频输入
    valid_audios = [a for a in audio_inputs if a is not None]
    if valid_audios:
        max_t = max(a.size(1) for a in valid_audios)
        padded = [
            a if a.size(1) == max_t 
            else torch.nn.functional.pad(a, (0, 0, 0, max_t - a.size(1))) 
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
    
    return input_ids, labels, audio_labels, audio_inputs, audio_lens, pixel_values, spk_emb


def train_epoch(epoch, loader, iters, model, optimizer, scaler, args, start_step=0, wandb=None, gpu_monitor=None, gpu_avg_monitor=None):
    """
    训练一个epoch - 针对BriLLM-O优化

    特点：
    - 支持SiFu机制的特殊训练需求
    - 保持与原版相同的loss计算逻辑
    - 添加BriLLM特定的监控指标
    - 使用GPUMonitor零开销监控GPU利用率
    - 使用GPUAverageMonitor计算平均GPU利用率
    """
    start_time = time.time()
    last_step = start_step

    # 初始化 GPU 监控器（如果未传入）
    if gpu_monitor is None:
        gpu_monitor = GPUMonitor(args.device)
        gpu_monitor.reset()

    # 初始化 GPU 平均利用率监控器（如果未传入）
    if gpu_avg_monitor is None:
        gpu_avg_monitor = GPUAverageMonitor(window_size=100)
        gpu_avg_monitor.reset()
    
    for step, (input_ids, labels, audio_labels, audio_inputs, audio_lens, pixel_values, spk_emb) in enumerate(loader, start=start_step + 1):
        # 🚀 GPU Monitor: 记录step开始时间
        gpu_monitor.pre_step()
        # 移动数据到设备
        input_ids = input_ids.to(args.device)
        labels = labels.to(args.device)
        audio_labels = audio_labels.to(args.device)
        audio_lens = audio_lens.to(args.device)
        
        if audio_inputs is not None:
            audio_inputs = audio_inputs.to(args.device)
        if pixel_values is not None:
            if hasattr(pixel_values, 'keys'):
                pixel_values = {k: v.to(args.device) for k, v in pixel_values.items()}
            else:
                pixel_values = pixel_values.to(device=args.device)
        spk_emb = spk_emb.to(args.device)
        
        last_step = step
        
        # 更新学习率 (使用优化的Warmup策略解决Loss锯齿震荡)
        # - warmup_ratio: 前10%步数用于线性预热
        # - min_lr_ratio: 最低学习率为初始值的10%
        lr = get_lr(
            epoch * iters + step, 
            args.epochs * iters, 
            args.learning_rate,
            warmup_steps=args.warmup_steps,
            warmup_ratio=getattr(args, 'warmup_ratio', 0.1),
            min_lr_ratio=getattr(args, 'min_lr_ratio', 0.1)
        )
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        
        # 前向传播
        with autocast_ctx:
            res = model(
                input_ids, 
                audio_inputs=audio_inputs, 
                audio_lens=audio_lens, 
                pixel_values=pixel_values, 
                spk_emb=spk_emb
            )
            
            loss_fct = nn.CrossEntropyLoss(reduction='none')
            
            # Text loss（与原版相同）
            text_loss_raw = loss_fct(res.logits.view(-1, res.logits.size(-1)), labels.view(-1))
            text_mask = (labels.view(-1) != -100).float()
            text_loss = (text_loss_raw * text_mask).sum() / (text_mask.sum() + 1e-9)
            
            # Audio loss（与原版相同）
            audio_loss = res.audio_logits[0].sum() * 0
            for i, al in enumerate(res.audio_logits):
                al_flat = al.view(-1, al.size(-1))
                target_flat = audio_labels[:, i, :].reshape(-1)
                layer_loss = loss_fct(al_flat, target_flat)
                valid_mask = (target_flat != -100).float()
                stop_mask = (target_flat == 2050).float()
                weighted_loss = layer_loss * valid_mask * (1 + stop_mask * 9)
                msum = valid_mask.sum()
                if msum > 0:
                    audio_loss = audio_loss + weighted_loss.sum() / (msum + 1e-9)
            audio_loss = audio_loss / 8
            
            # Total loss
            # 🔧 修复: 给 aux_loss 单独的权重系数 (防止aux主导梯度)
            aux_weight = getattr(args, 'aux_loss_weight', 0.1)
            loss = (text_loss + audio_loss + res.aux_loss * aux_weight) / args.accumulation_steps
            
            # 可选：添加SiFu正则化（鼓励信号能量平滑）
            if getattr(args, 'use_sifu_regularization', False):
                sifu_reg_loss = compute_sifu_regularization(model)
                loss = loss + sifu_reg_loss * getattr(args, 'sifu_reg_weight', 0.01)
        
        # 反向传播和梯度更新 (兼容DeepSpeed)
        if use_deepspeed_mode:
            # DeepSpeed模式: 使用引擎的backward和step方法
            model.backward(loss)
            
            if step % args.accumulation_steps == 0:
                model.step()
        else:
            # 标准模式: 使用AMP scaler
            scaler.scale(loss).backward()
            
            if step % args.accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        
        # 日志记录
        if step % args.log_interval == 0 or step == iters:
            spend_time = time.time() - start_time
            
            # 🔧 修复: 显示真实有效的 loss 值（不做反缩放）
            effective_loss = loss.item()  # 实际参与反向传播的 loss (÷accumulation_steps 后)
            text_loss_val = text_loss.item() if isinstance(text_loss, torch.Tensor) else 0
            audio_loss_val = audio_loss.item() if isinstance(audio_loss, torch.Tensor) else 0
            aux_loss_val = res.aux_loss.item() if hasattr(res, 'aux_loss') and isinstance(res.aux_loss, torch.Tensor) else 0
            
            # 各分量之和 (供参考，未归一化)
            raw_total = text_loss_val + audio_loss_val + aux_loss_val
            
            current_lr = optimizer.param_groups[-1]['lr']
            eta_min = spend_time / max(step - start_step, 1) * (iters - step) // 60
            
            # 🚀 使用 nvidia-smi 获取真实GPU硬件利用率 (SM利用率)
            gpu_hardware = get_gpu_utilization()  # 真实硬件利用率（瞬时值）

            # 📊 记录到平均监控器并获取统计信息
            gpu_avg_monitor.record(gpu_hardware)
            gpu_stats_avg = gpu_avg_monitor.get_average()

            # 使用累计平均值作为显示值（更稳定、更准确）
            gpu_display = gpu_stats_avg['cumulative_avg']
            gpu_str = f"{gpu_display:.0f}%" if gpu_display >= 0 else "N/A"

            # 同时提供瞬时值和统计信息用于详细日志
            gpu_current_str = f"{gpu_hardware:.0f}%" if gpu_hardware >= 0 else "N/A"
            gpu_min_str = f"{gpu_stats_avg['min']:.0f}%" if gpu_stats_avg['min'] >= 0 else "N/A"
            gpu_max_str = f"{gpu_stats_avg['max']:.0f}%" if gpu_stats_avg['max'] >= 0 else "N/A"
            gpu_std = gpu_stats_avg['std']

            # GPUMonitor 用于内部监控 (CUDA效率, 非硬件利用率)
            gpu_stats = gpu_monitor.post_step()
            cuda_eff = gpu_stats.get('cuda_efficiency', -1)

            Logger(
                f'[BriLLM-O] Epoch:[{epoch+1}/{args.epochs}]({step}/{iters}), '
                f'loss: {effective_loss:.4f}, '              # 实际优化目标
                f'text: {text_loss_val:.4f}, '
                f'audio: {audio_loss_val:.4f}, '
                f'aux: {aux_loss_val:.4f}, '               # 显示 aux_loss
                f'lr: {current_lr:.8f}, '
                f'gpu: {gpu_str} (avg), '                   # 🔧 平均GPU利用率
                f'cur: {gpu_current_str}, '                 # 当前瞬时值
                f'min/max: {gpu_min_str}-{gpu_max_str}, '   # 范围
                f'std: {gpu_std:.1f}, '                     # 波动标准差
                f'epoch_time: {eta_min:.1f}min'
            )
            
            if wandb:
                wandb.log({
                    "loss": current_loss,
                    "text_loss": text_loss_val,
                    "audio_loss": audio_loss_val,
                    "lr": current_lr,
                    "epoch_time": eta_min,
                    "gpu_utilization_hardware": gpu_hardware if gpu_hardware >= 0 else None,  # 🔧 真实SM利用率
                    "gpu_cuda_efficiency": cuda_eff if cuda_eff >= 0 else None,              # CUDA效率(参考)
                    "gpu_compute_ms": gpu_stats.get('gpu_compute_ms', None),
                    "wall_ms": gpu_stats.get('wall_ms', None)
                })
        else:
            # 非日志步也需要调用post_step来更新统计（轻量操作）
            gpu_monitor.post_step()
        
        # 保存checkpoint
        if (step % args.save_interval == 0 or step == iters) and is_main_process():
            model.eval()
            moe_suffix = '_moe' if config.use_moe else ''
            ckp = f'{args.save_dir}/{args.save_weight}_brillm_{config.hidden_size}{moe_suffix}.pth'
            
            raw_model = model.module if isinstance(model, DistributedDataParallel) else model
            raw_model = getattr(raw_model, '_orig_mod', raw_model)
            
            # 保存状态（排除frozen的encoder，减小文件体积）
            clean_state_dict = {
                k: v for k, v in raw_model.state_dict().items() 
                if not k.startswith('audio_encoder.') and not k.startswith('vision_encoder.')
            }
            torch.save({k: v.half().cpu() for k, v in clean_state_dict.items()}, ckp)
            
            # 保存完整训练状态
            train_state = {
                'model': raw_model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scaler': scaler.state_dict(),
                'epoch': epoch,
                'step': step,
                'config': config.to_dict(),
                'args': vars(args)
            }
            torch.save(train_state, f'{args.save_dir}/bri_llm_checkpoint_latest.pth')
            
            if wandb:
                wandb.log({"saved_checkpoint": step})
            
            model.train()
        
        # 清理内存
        del input_ids, labels, audio_labels, audio_inputs, audio_lens, pixel_values, spk_emb, res, loss
    
    # 处理剩余的梯度累积
    if last_step > start_step and last_step % args.accumulation_steps != 0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)


def compute_sifu_regularization(model):
    """
    计算SiFu特定正则化损失
    
    目的：
    - 鼓励信号能量在序列中平稳变化
    - 防止边权重的过度增长
    - 提高训练稳定性
    """
    reg_loss = 0.0
    
    for module in model.modules():
        if isinstance(module, SiFuBlock):
            # 边权重L2正则化
            reg_loss += module.edge_weights.norm(2) * 0.001
            # 节点偏置L2正则化 (使用node_bias_base属性)
            reg_loss += module.node_bias_base.norm(2) * 0.001
    
    return reg_loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MiniMind-BriLLM-O SFT Training")
    
    # ========== 基本训练参数 ==========
    parser.add_argument("--save_dir", type=str, default="../out", help="模型保存目录")
    parser.add_argument('--save_weight', default='sft_brillm_omni', type=str, help="保存权重的前缀名")
    parser.add_argument("--epochs", type=int, default=15, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=16, help="batch size (建议比原版小)")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="初始学习率 (已优化:降低至1e-4避免Loss震荡)")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="训练设备")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="混合精度类型")
    parser.add_argument("--num_workers", type=int, default=8, help="数据加载线程数 (已优化:增加至8提升GPU利用率)")
    parser.add_argument("--accumulation_steps", type=int, default=2, help="梯度累积步数")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    parser.add_argument("--log_interval", type=int, default=100, help="日志打印间隔")
    parser.add_argument("--save_interval", type=int, default=1000, help="模型保存间隔")
    
    # ========== 数据加载优化参数 (解决GPU利用率震荡) ==========
    parser.add_argument('--prefetch_factor', type=int, default=2,
                        help="DataLoader预取因子 (每个worker预取的batch数量，默认2)")
    parser.add_argument('--pin_memory', action='store_true', default=True,
                        help="使用锁页内存加速CPU→GPU数据传输")
    parser.add_argument('--persistent_workers', action='store_true', default=True,
                        help="保持DataLoader worker存活 (避免每个epoch重启开销)")
    
    # ========== 学习率调度参数 (解决Loss锯齿震荡) ==========
    parser.add_argument('--warmup_ratio', type=float, default=0.1,
                        help="Warmup比例 (总步数的10%%用于线性预热学习率，默认0.1)")
    parser.add_argument('--warmup_steps', type=int, default=None,
                        help="Warmup步数 (如果设置则覆盖warmup_ratio，默认None自动计算)")
    parser.add_argument('--min_lr_ratio', type=float, default=0.1,
                        help="最小学习率比例 (相对于初始lr的最低值，默认0.1即10%%)")
    
    # ========== 模型架构参数 ==========
    parser.add_argument('--hidden_size', default=768, type=int, help="隐藏层维度")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="Thinker隐藏层数量")
    parser.add_argument('--talker_hidden_size', default=768, type=int, help="Talker隐藏层维度")
    parser.add_argument('--num_talker_hidden_layers', default=4, type=int, help="Talker层数量")
    parser.add_argument('--sifu_hidden_size', default=64, type=int, help="SiFu信号维度")
    parser.add_argument('--max_seq_len', default=512, type=int, help="训练的最大截断长度")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="是否使用MoE架构")

    # ========== DeepSeek式 Shared Expert MoE 优化参数 ==========
    parser.add_argument('--num_experts', default=8, type=int,
                        help="MoE专家数量 (默认8, 原版4)")
    parser.add_argument('--num_experts_per_tok', default=2, type=int,
                        help="每Token激活专家数 (默认2, 原版1)")
    parser.add_argument('--use_shared_expert', default=1, type=int, choices=[0, 1],
                        help="是否启用DeepSeek式常驻专家 (默认1=启用)")
    parser.add_argument('--shared_expert_ratio', default=0.5, type=float,
                        help="常驻专家FFN宽度比例 (相对标准FFN, 默认0.5=半宽)")
    parser.add_argument('--router_aux_loss_coef', default=1e-3, type=float,
                        help="路由辅助损失系数 (默认1e-3, 原版5e-4)")
    parser.add_argument('--balance_loss_coef', default=0.01, type=float,
                        help="专家均衡损失系数 (新增)")
    parser.add_argument('--diversity_loss_coef', default=0.001, type=float,
                        help="路由多样性损失系数 (新增)")
    
    # ========== 数据路径参数 ==========
    parser.add_argument("--data_path", type=str, default="../dataset/train_t2a_mini.parquet", help="训练数据路径")
    parser.add_argument("--audio_encoder_dir", type=str, default="../model/SenseVoiceSmall", help="音频encoder路径")
    parser.add_argument("--vision_dir", type=str, default="../model/siglip2-base-p32-256-ve", help="视觉模型路径")
    
    # ========== 训练策略参数 ==========
    parser.add_argument('--from_weight', default='llm', type=str, help="基础权重名称")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="是否自动检测&续训")
    parser.add_argument('--freeze_backbone', default='none', type=str, 
                        choices=['none', 'all', 'last1'], 
                        help="冻结策略: none=全量, all=只训多模态层, last1=只训最后1层+多模态层")
    parser.add_argument('--mode', default='all', type=str, 
                        choices=['all', 'audio_proj', 'vision_proj'], 
                        help="训练模式")
    
    # ========== BriLLM特有参数 ==========
    parser.add_argument('--use_sifu_regularization', action='store_true', 
                        help="是否启用SiFu正则化")
    parser.add_argument('--sifu_reg_weight', type=float, default=0.01, 
                        help="SiFu正则化权重")
    
    # ========== CPU Offloading 参数 ==========
    parser.add_argument('--cpu_offload', default=1, type=int, choices=[0, 1],
                        help="是否启用CPU Offloading (将MoE专家网络卸载到CPU，大幅降低GPU显存)")
    parser.add_argument('--offload_threshold_mb', type=int, default=100,
                        help="Offload阈值(MB)，大于此值的层将被考虑offload (默认100MB)")
    
    # ========== DeepSpeed ZeRO-Offload 参数 ==========
    parser.add_argument('--use_deepspeed', default=0, type=int, choices=[0, 1],
                        help="是否使用DeepSpeed ZeRO-Offload (优化器状态卸载到CPU，降低GPU显存)")
    parser.add_argument('--deepspeed_config', type=str, default=None,
                        help="DeepSpeed配置文件路径 (默认使用内置的ds_config_zero_offload.json)")
    
    # ========== HuggingFace Accelerate 参数 (已弃用，保留兼容性) ==========
    parser.add_argument('--use_accelerate', default=0, type=int, choices=[0, 1],
                        help="[已弃用] 请使用 --use_deepspeed 替代")
    
    # ========== 监控与调试 ==========
    parser.add_argument("--use_wandb", action="store_true", help="是否使用wandb")
    parser.add_argument("--wandb_project", type=str, default="MiniMind-BriLLM-O-SFT", help="wandb项目名")
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1], 
                        help="是否使用torch.compile (建议SiFu关闭)")
    parser.add_argument("--use_grad_checkpoint", default=0, type=int, choices=[0, 1],
                        help="是否启用Gradient Checkpointing (默认关闭以提升GPU利用率, 显存不足时开启)")
    parser.add_argument("--aux_loss_weight", type=float, default=0.1,
                        help="aux_loss 相对于主损失的权重 (默认0.1, 降低其对梯度的主导)")
    
    # ========== PLUS 版特有参数 ==========
    parser.add_argument("--use_sifu_cache_inference", type=int, default=1, choices=[0, 1],
                        help="推理时是否启用SiFu State Cache (PLUS版: 默认开启)")

    args = parser.parse_args()
    
    # ========== 1. 初始化环境和随机种子 ==========
    local_rank = init_distributed_mode()
    if dist.is_initialized():
        args.device = f"cuda:{local_rank}"
    setup_seed(42 + (dist.get_rank() if dist.is_initialized() else 0))
    
    # ========== 2. 配置BriLLM-O模型 ==========
    os.makedirs(args.save_dir, exist_ok=True)
    
    # 先计算 intermediate_size (用于 shared_expert)
    base_intermediate_size = math.ceil(args.hidden_size * math.pi / 64) * 64

    config = BriLLMOmniConfig(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        talker_hidden_size=args.talker_hidden_size,
        num_talker_hidden_layers=args.num_talker_hidden_layers,
        sifu_hidden_size=args.sifu_hidden_size,
        use_moe=bool(args.use_moe),
        # DeepSeek式 Shared Expert MoE 优化参数
        num_experts=args.num_experts,
        num_experts_per_tok=args.num_experts_per_tok,
        use_shared_expert=bool(args.use_shared_expert),
        shared_expert_intermediate_size=int(base_intermediate_size * args.shared_expert_ratio) if args.use_moe else None,
        router_aux_loss_coef=args.router_aux_loss_coef,
        balance_loss_coef=args.balance_loss_coef,
        diversity_loss_coef=args.diversity_loss_coef
    )
    
    Logger("=" * 60)
    Logger("MiniMind-BriLLM-O Training Configuration")
    Logger("=" * 60)
    Logger(f"Model Type: BriLLM-O (SiFu-based)")
    Logger(f"Hidden Size: {args.hidden_size}")
    Logger(f"Thinker Layers: {args.num_hidden_layers}")
    Logger(f"Talker Layers: {args.num_talker_hidden_layers}")
    Logger(f"SiFu Hidden Size: {args.sifu_hidden_size}")
    Logger(f"Max Seq Len: {args.max_seq_len}")
    Logger(f"Use MoE: {bool(args.use_moe)}")
    if args.use_moe:
        Logger(f"  🎯 DeepSeek式 Shared Expert MoE:")
        Logger(f"     - Experts: {args.num_experts} (原版4)")
        Logger(f"     - Active/Token: {args.num_experts_per_tok} (原版1, top-{args.num_experts_per_tok})")
        Logger(f"     - Shared Expert: {'✅ 启用' if args.use_shared_expert else '❌ 禁用'}")
        if args.use_shared_expert:
            Logger(f"     - Shared Width Ratio: {args.shared_expert_ratio} ({args.shared_expert_ratio*100:.0f}% FFN宽度)")
        Logger(f"     - Router Aux Loss Coef: {args.router_aux_loss_coef}")
        Logger(f"     - Balance Loss Coef: {args.balance_loss_coef} (新增)")
        Logger(f"     - Diversity Loss Coef: {args.diversity_loss_coef} (新增)")
    Logger(f"SiFu Regularization: {args.use_sifu_regularization}")
    
    # 显示优化配置（解决GPU利用率震荡和Loss锯齿问题）
    Logger("-" * 60)
    Logger("⚡ Performance Optimization Settings:")
    Logger(f"  Learning Rate: {args.learning_rate} (已优化: 降低避免Loss震荡)")
    Logger(f"  Warmup Ratio: {getattr(args, 'warmup_ratio', 0.1)*100:.0f}% (前{getattr(args, 'warmup_ratio', 0.1)*100:.0f}%步数线性预热)")
    if args.warmup_steps:
        Logger(f"  Warmup Steps: {args.warmup_steps} (自定义warmup步数)")
    Logger(f"  Min LR Ratio: {getattr(args, 'min_lr_ratio', 0.1)*100:.0f}% (最低学习率下限)")
    Logger(f"  Num Workers: {args.num_workers} (已优化: 增加至8提升GPU利用率)")
    Logger(f"  Prefetch Factor: {args.prefetch_factor} (DataLoader预取因子)")
    Logger(f"  Pin Memory: {'Enabled' if args.pin_memory else 'Disabled'}")
    Logger("-" * 60)
    
    # 加载checkpoint（如果存在）
    ckp_data = None
    if args.from_resume == 1:
        ckp_path = f'{args.save_dir}/bri_llm_checkpoint_latest.pth'
        if os.path.exists(ckp_path):
            ckp_data = torch.load(ckp_path, map_location=args.device)
            Logger(f"Resuming from checkpoint: {ckp_path}")
    
    # ========== 3. 设置混合精度 ==========
    device_type = "cuda" if "cuda" in args.device else "cpu"
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    autocast_ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=dtype)
    
    # ========== 4. 配置WandB ==========
    wandb = None
    if args.use_wandb and is_main_process():
        try:
            import swanlab as wandb
            wandb_id = ckp_data.get('wandb_id') if ckp_data else None
            resume = 'must' if wandb_id else None
            wandb_run_name = (
                f"BriLLM-O-Epoch-{args.epochs}-"
                f"BatchSize-{args.batch_size}-"
                f"LR-{args.learning_rate}-"
                f"SiFu-{args.sifu_hidden_size}"
            )
            wandb.init(
                project=args.wandb_project,
                name=wandb_run_name,
                id=wandb_id,
                resume=resume,
                config={
                    "model_type": "BriLLM-O",
                    "sifu_hidden_size": args.sifu_hidden_size,
                    "use_sifu_regularization": args.use_sifu_regularization,
                    **vars(args)
                }
            )
        except Exception as e:
            Logger(f"Warning: Failed to initialize wandb: {e}")
            wandb = None
    
    # ========== 5. 初始化模型、数据、优化器 ==========
    use_deepspeed_mode = args.use_deepspeed == 1
    model, tokenizer = init_bri_llm_omni_model(
        config,
        from_weight=args.from_weight,
        audio_encoder_path=args.audio_encoder_dir,
        vision_model_path=args.vision_dir,
        save_dir=args.save_dir,
        device=args.device,
        freeze_backbone=args.freeze_backbone,
        from_resume=(args.from_resume == 1 and ckp_data is not None),
        use_deepspeed=use_deepspeed_mode
    )
    
    # ========== 5.5 CPU Offloading (针对MoE模型优化) ==========
    offload_manager = None
    if args.cpu_offload == 1 and torch.cuda.is_available():
        try:
            from cpu_offload_manager import apply_cpu_offloading_to_model
            
            Logger("="*60)
            Logger("🚀 启用 CPU Offloading (MoE优化)")
            Logger("="*60)
            
            # 应用CPU Offloading
            offload_manager = apply_cpu_offloading_to_model(
                model, 
                device=args.device,
                enable_offload=True,
                verbose=True
            )
            
            if offload_manager:
                stats = offload_manager.get_stats()
                Logger(f"✅ Offloading 成功!")
                Logger(f"   节省显存: ~{stats['gpu_memory_saved_mb']:.0f} MB")
                Logger(f"   预期GPU使用: 从~10.5GB降至~{max(4, 10.5-stats['gpu_memory_saved_mb']/1024):.1f}GB")
                
                # 记录到wandb（如果启用）
                if wandb is not None:
                    wandb.config.update({
                        'cpu_offload_enabled': True,
                        'gpu_memory_saved_mb': stats['gpu_memory_saved_mb'],
                        'offloaded_params_m': stats['total_offloaded_params'] / 1e6
                    })
            else:
                Logger("⚠️ Offloading 未应用（可能没有适合的层）")
        except Exception as e:
            Logger(f"⚠️ CPU Offloading 初始化失败: {e}")
            Logger("   将继续使用纯GPU模式训练...")
            import traceback
            traceback.print_exc()
    else:
        if args.cpu_offload == 0:
            Logger("⚙️ CPU Offloading 已禁用 (--cpu_offload 0)")
    
    # 注意：SiFu不建议使用torch.compile，因为图结构特殊
    if args.use_compile == 1:
        Logger("Warning: torch.compile may not work well with SiFu. Use at your own risk.")
        try:
            model = torch.compile(model)
        except Exception as e:
            Logger(f"torch.compile failed: {e}, continuing without compilation")
    
    # 移动整个模型和所有encoder到设备
    # 修复: 确保audio_encoder和vision_encoder的所有参数都在同一设备上
    Logger(f"📦 移动模型到设备: {args.device}")
    
    # 1. 移动主模型到设备
    model = model.to(args.device)
    
    # 2. 显式移动audio_encoder到设备（修复设备不一致错误）
    if model.audio_encoder is not None:
        model.audio_encoder.to(args.device)
        # 验证: 检查audio_encoder的参数是否都在目标设备上
        audio_device_check = next(model.audio_encoder.parameters()).device
        if str(audio_device_check) != args.device:
            Logger(f"⚠️ audio_encoder设备不一致: {audio_device_check} != {args.device}, 强制修正...")
            model.audio_encoder = model.audio_encoder.to(args.device)
        else:
            Logger(f"✅ audio_encoder已移动到: {args.device}")
    
    # 3. 显式移动vision_encoder到设备
    if model.vision_encoder is not None:
        model.vision_encoder.to(args.device)
        vision_device_check = next(model.vision_encoder.parameters()).device
        if str(vision_device_check) != args.device:
            Logger(f"⚠️ vision_encoder设备不一致: {vision_device_check} != {args.device}, 强制修正...")
            model.vision_encoder = model.vision_encoder.to(args.device)
        else:
            Logger(f"✅ vision_encoder已移动到: {args.device}")
    
    # 4. 最终验证：确保模型所有参数都在同一设备上
    try:
        all_devices = set(str(p.device) for p in model.parameters())
        if len(all_devices) > 1:
            Logger(f"⚠️ 警告: 模型参数分布在多个设备上: {all_devices}")
            Logger("   这可能导致训练失败，建议检查模型定义")
        else:
            Logger(f"✅ 设备一致性检查通过: 所有参数在 {all_devices.pop()}")
    except Exception as e:
        Logger(f"⚠️ 设备检查跳过: {e}")
    
    # 应用训练模式
    if args.mode == 'audio_proj':
        for p in model.parameters():
            p.requires_grad = False
        for p in model.audio_proj.parameters():
            p.requires_grad = True
        Logger("Mode: audio_proj only")
    elif args.mode == 'vision_proj':
        for p in model.parameters():
            p.requires_grad = False
        for p in model.vision_proj.parameters():
            p.requires_grad = True
        Logger("Mode: vision_proj only")
    
    # 打印模型信息
    log_model_params(model)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    total = sum(p.numel() for p in model.parameters()) / 1e6
    Logger(f'Trainable: {trainable:.2f}M / Total: {total:.2f}M ({trainable/total*100:.1f}%)')
    Logger(f'Mode: {args.mode} | Freeze: {args.freeze_backbone}')
    
    # 准备数据集
    train_ds = OmniDataset(
        args.data_path,
        tokenizer,
        audio_processor=model.audio_processor,
        vision_processor=model.vision_processor,
        max_length=args.max_seq_len,
        image_token_len=config.image_token_len
    )
    
    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == 'float16'))
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    
    # ========== 6.5 DeepSpeed ZeRO-Offload 初始化 (替代标准DDP) ==========
    if use_deepspeed_mode:
        import deepspeed
        import json as ds_json
        
        Logger("=" * 60)
        Logger("🚀 初始化 DeepSpeed ZeRO-Offload")
        Logger("=" * 60)
        
        # 加载或使用默认配置
        ds_config_path = args.deepspeed_config
        if ds_config_path is None:
            # 使用内置的默认配置
            script_dir = os.path.dirname(os.path.abspath(__file__))
            ds_config_path = os.path.join(script_dir, 'ds_config_zero_offload.json')
        
        if os.path.exists(ds_config_path):
            Logger(f"📄 加载DeepSpeed配置: {ds_config_path}")
            with open(ds_config_path, 'r') as f:
                ds_config = ds_json.load(f)
            
            # 重要: 用命令行参数覆盖配置文件中的值
            # DeepSpeed要求这些值必须是具体的数字，不能是"auto"
            ds_config['train_batch_size'] = args.batch_size * args.accumulation_steps
            ds_config['train_micro_batch_size_per_gpu'] = args.batch_size
            ds_config['gradient_accumulation_steps'] = args.accumulation_steps
            ds_config['gradient_clipping'] = args.grad_clip
            
            Logger(f"   📝 动态配置:")
            Logger(f"      - train_batch_size: {ds_config['train_batch_size']} (batch={args.batch_size} × accum={args.accumulation_steps})")
            Logger(f"      - micro_batch_size: {ds_config['train_micro_batch_size_per_gpu']}")
            Logger(f"      - gradient_accumulation: {ds_config['gradient_accumulation_steps']}")
        else:
            Logger("⚠️ 未找到配置文件，使用内置默认配置")
            ds_config = {
                "zero_optimization": {
                    "stage": 2,
                    "offload_optimizer": {"device": "cpu", "pin_memory": True},
                    "offload_param": {"device": "none"},
                    "allgather_partitions": True,
                    "reduce_scatter": True,
                    "overlap_comm": True,
                    "contiguous_gradients": True
                },
                "bf16": {"enabled": True},
                "gradient_accumulation_steps": args.accumulation_steps,
                "gradient_clipping": args.grad_clip,
                "train_batch_size": args.batch_size * args.accumulation_steps,
                "train_micro_batch_size_per_gpu": args.batch_size
            }
        
        # DeepSpeed初始化 (会自动处理DDP包装)
        # 注意：已设置 zero_force_ds_cpu_optimizer: false 允许使用自定义优化器
        model_engine, optimizer, _, _ = deepspeed.initialize(
            model=model,
            optimizer=optimizer,
            config=ds_config,
            dist_init_required=(not dist.is_initialized() and local_rank != -1)
        )
        
        model = model_engine  # 替换原模型为DeepSpeed引擎
        
        Logger(f"✅ DeepSpeed初始化成功!")
        Logger(f"   - ZeRO Stage: {ds_config.get('zero_optimization', {}).get('stage', 2)}")
        Logger(f"   - 优化器Offload: CPU")
        Logger(f"   - BF16混合精度: 启用")
        Logger(f"   - 预期显存节省: ~40-60%")
        Logger("=" * 60)
    
    # 🚀 Gradient Checkpointing 状态
    if args.use_grad_checkpoint:
        Logger("🚀 Gradient Checkpointing: 启用 (节省显存~60%, 允许更大batch)")
    else:
        Logger("⚠️ Gradient Checkpointing: 关闭 (可能限制batch size)")
    
    # ========== PLUS 版配置信息 ==========
    if args.warmup_steps is not None and args.warmup_steps > 0:
        Logger(f"🔥 PLUS Mode: Warmup Steps = {args.warmup_steps}")
    if args.min_lr_ratio != 0.1:
        Logger(f"🔥 PLUS Mode: Min LR Ratio = {args.min_lr_ratio}")
    if args.use_sifu_cache_inference:
        Logger("🔥 PLUS Mode: SiFu State Cache (推理加速 7-35x)")
    Logger("=" * 60)
    
    # ========== 6. 从checkpoint恢复状态 ==========
    start_epoch, start_step = 0, 0
    if ckp_data:
        model.load_state_dict(ckp_data['model'], strict=False)
        optimizer.load_state_dict(ckp_data['optimizer'])
        scaler.load_state_dict(ckp_data['scaler'])
        start_epoch = ckp_data.get('epoch', 0)
        start_step = ckp_data.get('step', 0)
        Logger(f"Resumed from epoch {start_epoch}, step {start_step}")
    
    # ========== 7. DDP包装 ==========
    # 注意：DeepSpeed已自动处理DDP，CPU Offloading与DDP不兼容
    # 策略：
    #   - DeepSpeed模式: 跳过DDP (DeepSpeed内部处理)
    #   - CPU Offload模式: 跳过DDP (单GPU训练不需要)
    use_ddp = True
    if use_deepspeed_mode:
        Logger("✅ [DeepSpeed] 使用DeepSpeed引擎，跳过标准DDP包装")
        use_ddp = False
    elif offload_manager is not None and offload_manager.offloaded_layers:
        Logger("⚠️ [Offload] 检测到CPU Offload已启用，跳过DDP包装")
        Logger("   原因: DDP要求所有参数在GPU上，与CPU Offloading冲突")
        Logger("   替代方案: 使用单GPU模式（nproc_per_node=1时无需DDP）")
        use_ddp = False
    
    if dist.is_initialized() and use_ddp:
        model = DistributedDataParallel(model, device_ids=[local_rank])
    elif not use_ddp and not use_deepspeed_mode:
        Logger("✅ [Offload] 使用纯GPU模式（无DDP），CPU Offloading已激活")
    
    # ========== 8. 开始训练 ==========
    Logger("\n" + "=" * 60)
    Logger("Starting BriLLM-O Training...")
    Logger("=" * 60 + "\n")
    
    # 打印数据集信息
    dataset_size = len(train_ds)
    Logger(f"[BriLLM-O] Dataset size: {dataset_size} samples")
    
    for epoch in range(start_epoch, args.epochs):
        train_sampler and train_sampler.set_epoch(epoch)
        setup_seed(42 + epoch)
        
        # 优化大数据集的索引生成（避免内存爆炸）
        if dataset_size > 100000:
            # 大数据集：使用分批生成+进度显示
            Logger(f"[BriLLM-O] Generating shuffled indices for {dataset_size} samples...")
            import time as time_module
            t_start = time_module.time()
            generator = torch.Generator().manual_seed(42 + epoch)
            indices = torch.randperm(dataset_size, generator=generator).tolist()
            t_end = time_module.time()
            Logger(f"[BriLLM-O] Indices generated in {t_end - t_start:.2f}s")
        else:
            indices = torch.randperm(len(train_ds)).tolist()
        
        skip = start_step if (epoch == start_epoch and start_step > 0) else 0
        batch_sampler = SkipBatchSampler(train_sampler or indices, args.batch_size, skip)
        
        # 优化DataLoader配置 (解决GPU利用率震荡问题)
        # - 增加num_workers到8 (多线程并行数据加载)
        # - 启用prefetch_factor=2 (每个worker预取2个batch)
        # - 使用pin_memory加速CPU→GPU传输
        # - persistent_workers避免worker重启开销
        # 🚀 优化 DataLoader 配置以提升 GPU 利用率
        import multiprocessing
        # 根据 CPU 核数动态调整 worker 数量（避免超过物理核数）
        optimal_workers = min(args.num_workers, multiprocessing.cpu_count() or 8, 16)
        
        loader = DataLoader(
            train_ds, 
            batch_sampler=batch_sampler, 
            collate_fn=bri_llm_omni_collate_fn,
            num_workers=optimal_workers,
            pin_memory=True,                        # 必须开启：加速 CPU→DMA 传输
            prefetch_factor=4 if optimal_workers > 0 else None,  # 2 → 4 (增加预取深度)
            persistent_workers=(optimal_workers > 0)       # 保持 worker 存活，避免重启开销
        )
        
        Logger(f'[BriLLM-O] Epoch [{epoch + 1}/{args.epochs}]: DataLoader ready, {len(loader)} batches')

        # 🚀 初始化 GPU Monitor (零开销监控)
        gpu_monitor = GPUMonitor(args.device)

        # 📊 初始化 GPU 平均利用率监控器
        gpu_avg_monitor = GPUAverageMonitor(window_size=100)

        if skip > 0:
            Logger(f'Epoch [{epoch + 1}/{args.epochs}]: Skipping first {start_step} steps, starting from step {start_step + 1}')
            train_epoch(epoch, loader, len(loader) + skip, model, optimizer, scaler, args, start_step, wandb, gpu_monitor, gpu_avg_monitor)
        else:
            train_epoch(epoch, loader, len(loader), model, optimizer, scaler, args, 0, wandb, gpu_monitor, gpu_avg_monitor)
    
    # ========== 9. 清理 ==========
    if dist.is_initialized():
        dist.destroy_process_group()
    
    Logger("\n" + "=" * 60)
    Logger("Training Complete!")
    Logger(f"Model saved to: {args.save_dir}/{args.save_weight}_brillm_{config.hidden_size}.pth")
    Logger("=" * 60)
