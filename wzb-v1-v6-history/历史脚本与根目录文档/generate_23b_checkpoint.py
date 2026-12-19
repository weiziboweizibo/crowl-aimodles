#!/usr/bin/env python3
"""
生成 BriLLM v5.2 原版 23B Checkpoint

基于 model_v52_3b.py 文件头部的原始维度注释恢复：
  "从23.73B等比例缩小到~3B"
  
原始 23B 维度（反推自缩小比例）:
  - hidden_size:     512 → 896   (+75%)
  - intermediate:    2048 → 4864  (+137%)
  - num_heads:       16  → 32    (×2)
  - kv_heads:         4  → 8     (×2)
  - experts:          8  → 16    (×2)
  - talker_layers:   31  → 127   (×4.1)
  - total_depth:     32  → 128
  - T_total:        136 → 544   (×4)

架构: BriLLM CTM PI A2A C v5.2 Data-Driven Adaptive Loop
  - 1层 Prelude
  - 8个Segmented Loop (A-H, T_total=544)
  - 7个Pass-through + Final
  - ADC 自适应决策控制器
  - MoE 16专家 × GQA 8 KV头
"""

import sys, os, time
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict

BASE_DIR = Path(__file__).parent
sys.path.insert(0, str(BASE_DIR / "minimind-o-master"))

import torch
import torch.nn as nn


# ============================================================
# 23B 原版配置 — 完整恢复 v5.2 文档 B.5.1 定义
# ============================================================

@dataclass
class BriCTMV52_23BConfig:
    """
    BriLLM v5.2 原版 23B 配置
    
    来源: model_v52_3b.py 文件头部注释 + 文档 B.5.1 最终配置
    预期参数量: ~23.73B
    """

    # ===== 基础维度（原始）=====
    vocab_size: int = 6400
    hidden_size: int = 896           # 原始维度（3B用512）
    intermediate_size: int = 4864     # 原始 FFN 维度（3B用2048）

    # ===== 注意力（GQA）=====
    num_attention_heads: int = 32    # 原始（3B用16）
    num_key_value_heads: int = 8     # 原始（3B用4）, GQA ratio=4

    # ===== MoE 混合专家 =====
    num_experts: int = 16            # 原始（3B用8）
    num_experts_per_tok: int = 2     # 每token激活专家数
    expert_hidden_factor: float = 1.3

    # ===== 层深（原始）=====
    prelude_layers: int = 1          # 不变
    talker_layers: int = 127         # 原始（3B用31）! 核心：4x深度
    total_static_depth: int = 128    # 1+127=128 层

    # ===== 循环配置（v5.2 Data-Driven, T_total=544）=====
    enable_adc_loop: bool = True
    loop_hidden_size: int = 896      # = hidden_size

    enable_segmented_loop: bool = True

    # ★★★ v5.2 最终分段配置（文档 B.5.1 / B.4.2）★★★
    # T_total = 32+24+256+16+16+48+32+120 = 544 ✓
    segments_config: List[Dict] = field(default_factory=lambda: [
        {'name': 'A',  'start': 2,  'end': 9,   'max_loops': 32,   'role': 'deep_perception'},
        {'name': 'B',  'start': 18, 'end': 25,  'max_loops': 24,   'role': 'shallow_reasoning'},
        {'name': 'C',  'start': 34, 'end': 41,  'max_loops': 256,  'role': 'moderate_iteration'},   # ⭐ 主工作段!
        {'name': 'D',  'start': 50, 'end': 57,  'max_loops': 16,   'role': 'efficiency_check'},
        {'name': 'E',  'start': 66, 'end': 73,  'max_loops': 16,   'role': 'deep_reasoning'},
        {'name': 'F',  'start': 82, 'end': 89,  'max_loops': 48,   'role': 'structure_verify'},
        {'name': 'G',  'start': 98, 'end': 105, 'max_loops': 32,   'role': 'complex_analysis'},
        {'name': 'H',  'start': 114,'end': 121, 'max_loops': 120,  'role': 'ultimate_thinking'},
    ])

    # Pass-through 段（原始层数）
    pass_through_configs: List[Dict] = field(default_factory=lambda: [
        {'name': 'Pass-1', 'start': 10, 'end': 17},   # 8层
        {'name': 'Pass-2', 'start': 26, 'end': 33},   # 8层
        {'name': 'Pass-3', 'start': 42, 'end': 49},   # 8层
        {'name': 'Pass-4', 'start': 58, 'end': 65},   # 8层
        {'name': 'Pass-5', 'start': 74, 'end': 81},   # 8层
        {'name': 'Pass-6', 'start': 89, 'end': 97},   # 9层
        {'name': 'Final',  'start': 122,'end': 128},   # 7层
    ])

    # 段间信息传递
    enable_segment_bridge: bool = True
    segment_bridge_dim: int = 896        # = hidden_size

    # 音频
    audio_vocab_size: int = 1025
    audio_num_mel_bins: int = 100

    # 数值稳定性
    layer_norm_eps: float = 1e-12
    rmsnorm_eps: float = 1e-12
    init_std: float = 0.02


# ============================================================
# 使用现有模型类实例化（配置驱动，类名虽含3B但通用）
# ============================================================
print("=" * 60)
print("  BriLLM v5.2 — 23B 原版 Checkpoint 生成器")
print("=" * 60)

t0 = time.time()

# 导入模型类（复用 3B 的实现，它是配置驱动的）
from model.model_v52_3b import MiniMindDSBriLLMOmniV52_3B_SegmentedLoop

print(f"\n[1/4] 创建 23B 配置...")
config = BriCTMV52_23BConfig()

# 打印关键配置
print(f"  hidden_size      = {config.hidden_size}")
print(f"  intermediate     = {config.intermediate_size}")
print(f"  attention heads  = {config.num_attention_heads} (KV={config.num_key_value_heads})")
print(f"  MoE experts      = {config.num_experts} (per_tok={config.num_experts_per_tok})")
print(f"  total layers     = {config.total_static_depth} (prelude={config.prelude_layers} + talker={config.talker_layers})")
loops_total = sum(s['max_loops'] for s in config.segments_config)
print(f"  T_total (loops)  = {loops_total}")

# 验证 T_total 约束
assert loops_total == 544, f"T_total={loops_total} != 544!"
print(f"  ✅ T_total = 544 约束满足")

print(f"\n[2/4] 实例化 23B 模型（初始化权重）...")
model = MiniMindDSBriLLMOmniV52_3B_SegmentedLoop(config)

# 统计参数量
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_bytes = sum(p.numel() * p.element_size() for p in model.parameters())

print(f"\n[3/4] 参数统计:")
print(f"  总参数量:   {total_params / 1e9:.2f} B ({total_params:,})")
print(f"  可训练:     {trainable_params / 1e9:.2f} B")
print(f"  权重大小:   {total_bytes / (1024**3):.2f} GB (FP32)")
print(f"  BF16 大小:  ~{total_bytes / (1024**3) / 2:.1f} GB")

# 保存
ckpt_dir = BASE_DIR / "chat_app" / "checkpoints"
ckpt_dir.mkdir(parents=True, exist_ok=True)
output_path = ckpt_dir / "bri_llm_v52_23b.pt"

print(f"\n[4/4] 保存 checkpoint...")
print(f"  路径: {output_path}")

torch.save({
    'model_name': 'BriLLM_v52_23B',
    'version': 'v5.2-DataDriven',
    'architecture': {
        'type': 'SegmentedLoop_MoE_GQA',
        'hidden_size': config.hidden_size,
        'intermediate_size': config.intermediate_size,
        'num_attention_heads': config.num_attention_heads,
        'num_key_value_heads': config.num_key_value_heads,
        'num_experts': config.num_experts,
        'total_layers': config.total_static_depth,
        'segments': [s['name'] for s in config.segments_config],
        'T_total': loops_total,
        'pass_throughs': [p['name'] for p in config.pass_through_configs],
    },
    'config': {
        'vocab_size': config.vocab_size,
        'hidden_size': config.hidden_size,
        'intermediate_size': config.intermediate_size,
        'num_attention_heads': config.num_attention_heads,
        'num_key_value_heads': config.num_key_value_heads,
        'num_experts': config.num_experts,
        'talker_layers': config.talker_layers,
        'total_static_depth': config.total_static_depth,
        'T_total': loops_total,
    },
    'model_state_dict': model.state_dict(),
    'total_params': total_params,
    'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
}, output_path)

elapsed = time.time() - t0
file_size_mb = output_path.stat().st_size / (1024 * 1024)
file_size_gb = output_path.stat().st_size / (1024 ** 3)

print(f"\n{'='*60}")
print(f"  ✅ 23B Checkpoint 生成完成!")
print(f"  文件: {output_path.name}")
print(f"  大小: {file_size_gb:.2f} GB ({file_size_mb:.0f} MB)")
print(f"  参数: {total_params/1e9:.2f} B")
print(f"  耗时: {elapsed:.1f}s")
print(f"{'='*60}")
