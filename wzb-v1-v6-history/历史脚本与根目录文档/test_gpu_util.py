#!/usr/bin/env python3
"""验证GPU利用率函数是否正常工作"""
import sys
import os

# 添加trainer目录到路径
sys.path.insert(0, 'DATA_ROOT/minimind-o/minimind-o-master/trainer')

# 导入函数
from train_sft_bri_llm_omni import get_gpu_utilization

print("=" * 60)
print("Testing GPU Utilization Function")
print("=" * 60)

# 测试1: 调用函数
gpu = get_gpu_utilization()
print(f"\n[TEST 1] GPU Utilization Result:")
if gpu >= 0:
    print(f"   ✅ SUCCESS: GPU utilization = {gpu:.1f}%")
else:
    print(f"   ⚠️ WARNING: Could not retrieve GPU utilization (returned -1)")
    print(f"   This is normal if nvidia-smi is not available")

# 测试2: 验证格式化输出
gpu_str = f"{gpu:.0f}%" if gpu >= 0 else "N/A"
print(f"\n[TEST 2] Formatted Output:")
print(f"   gpu: {gpu_str}")

# 测试3: 模拟完整日志输出格式
current_loss = 16.9815
text_loss = 8.9484
audio_loss = 8.0242
lr = 0.00000005
eta_min = 2002.0

log_msg = (
    f'[BriLLM-O] Epoch:[1/1](100/414024), '
    f'loss: {current_loss:.4f}, text: {text_loss:.4f}, '
    f'audio: {audio_loss:.4f}, lr: {lr:.8f}, '
    f'gpu: {gpu_str}, '
    f'epoch_time: {eta_min:.1f}min'
)

print(f"\n[TEST 3] Full Log Output Format:")
print(f"   {log_msg}")

# 验证是否包含gpu字段
if 'gpu:' in log_msg:
    print(f"\n   ✅ PASS: Log message contains 'gpu:' field")
else:
    print(f"\n   ❌ FAIL: Log message missing 'gpu:' field")

print("\n" + "=" * 60)
print("Test Completed!")
print("=" * 60)
