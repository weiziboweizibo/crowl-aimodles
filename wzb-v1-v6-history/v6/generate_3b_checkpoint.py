#!/usr/bin/env python3
"""
生成 BriLLM v5.2 3B 模型的 checkpoint 文件
输出: chat_app/checkpoints/bri_llm_v52_3b.pt
"""
import sys, os
from pathlib import Path

# 添加模型路径
BASE_DIR = Path(__file__).parent
sys.path.insert(0, str(BASE_DIR / "minimind-o-master"))

import torch

print("=" * 60)
print(" 生成 BriLLM v5.2 3B Checkpoint")
print("=" * 60)

# 导入 3B 模型
from model.model_v52_3b import MiniMindDSBriLLMOmniV52_3B_SegmentedLoop, BriCTMV52_3BConfig

# 实例化模型（会自动初始化权重）
print("\n[1/3] 初始化 3B 模型...")
config = BriCTMV52_3BConfig()
model = MiniMindDSBriLLMOmniV52_3B_SegmentedLoop(config)

# 统计参数量
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"  总参数量: {total_params / 1e9:.2f}B ({total_params:,})")
print(f"  可训练:   {trainable_params / 1e9:.2f}B")

# 确保输出目录存在
ckpt_dir = BASE_DIR / "chat_app" / "checkpoints"
ckpt_dir.mkdir(parents=True, exist_ok=True)

# 保存为 .pt 文件（state_dict 格式，与 API 兼容）
output_path = ckpt_dir / "bri_llm_v52_3b.pt"
print(f"\n[2/3] 保存 checkpoint → {output_path}")

torch.save({
    'model_name': 'BriLLM_v52_3B',
    'config': {
        'vocab_size': config.vocab_size,
        'hidden_size': config.hidden_size,
        'intermediate_size': config.intermediate_size,
        'num_attention_heads': config.num_attention_heads,
        'num_experts': config.num_experts,
        'talker_layers': config.talker_layers,
        'total_static_depth': config.total_static_depth,
    },
    'model_state_dict': model.state_dict(),
    'total_params': total_params,
}, output_path)

file_size_mb = output_path.stat().st_size / (1024 * 1024)
print(f"\n[3/3] 完成!")
print(f"  文件大小: {file_size_mb:.1f} MB")
print(f"  路径:     {output_path}")
print(f"\n现在可以启动后端 API 并在网页中加载此 checkpoint:")
print(f"  python api/server.py")
print(f"  npm run dev")
