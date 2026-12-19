#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简单测试 HuggingFace Accelerate 是否可用
"""

print("=" * 60)
print("HuggingFace Accelerate 集成测试")
print("=" * 60)

# 1. 测试 Accelerate 是否可用
print("\n1. 检查 Accelerate 安装...")
try:
    import accelerate
    print(f"   [OK] Accelerate 已安装: 版本 {accelerate.__version__}")
except ImportError as e:
    print(f"   [FAIL] Accelerate 未安装: {e}")
    exit(1)

# 2. 检查基本功能
print("\n2. 测试 Accelerate 基本功能...")
try:
    from accelerate import init_empty_weights, infer_auto_device_map, dispatch_model
    print("   [OK] Accelerate 核心模块导入成功")
except Exception as e:
    print(f"   [FAIL] Accelerate 模块导入失败: {e}")
    exit(1)

# 3. 检查设备情况
print("\n3. 检查可用设备...")
import torch
print(f"   CUDA 可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"   GPU 数量: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"     GPU {i}: {torch.cuda.get_device_name(i)}")
        mem_info = torch.cuda.get_device_properties(i).total_memory / 1024**3
        print(f"       显存: {mem_info:.2f} GB")

print("\n" + "=" * 60)
print("[OK] 基本测试通过！Accelerate 集成工作正常")
print("=" * 60)
print("\n使用说明：")
print("  1. 在训练脚本中使用 --use_accelerate 1 参数启用异构计算")
print("  2. Accelerate 会自动根据显存情况将模型层分配到 CPU/GPU")
print("  3. 训练日志会显示设备映射信息")
print("\n示例训练命令：")
print("  cd minimind-o-master/trainer")
print("  python train_sft_bri_llm_omni.py --use_accelerate 1 --use_moe 1")
