#!/usr/bin/env python3
"""
Launcher for BriLLM CTM PI Text-Only v5.2 0.4B — 真实数据集训练版

数据源: v42_Train_521GB (7个parquet, ~7.23亿条文本)
路径: MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/
Tokenizer: ./model (Qwen-style BPE)
"""

import os, sys, importlib.util

os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['PYTHONUNBUFFERED'] = '1'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128,expandable_segments:True'

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

# ============================================================
# 训练配置 (修改此处调整参数)
# ============================================================
TRAINING_ARGS = [
    # --- 数据配置 ---
    '--data_path', 'MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/',
    '--tokenizer_path', './model',
    # 不加 --use_fake_data → 使用真实 Parquet 数据

    # --- 模型/训练配置 ---
    '--bs', '3',                         # Batch Size (OOM at 4 w/o compile -> reduce to 3)
    '--gradient_accumulation_steps', '2', # 有效 BS = 16
    '--max_len', '768',                   # 序列长度
    '--epochs', '2',                      # 2 epochs, 子采样控制总时间
    '--lr', '3e-5',
    '--precision', 'bf16',

    # --- 性能优化 ---
    # 禁用 torch.compile! (与模型不兼容，产生NaN)
    # --use_compile 已移除
    '--use_checkpointing',                # 梯度检查点 (省显存)

    # --- 数据加载 ---
    '--min_text_length', '32',            # 最小文本长度(字符)
    '--num_data_workers', '8',            # 数据加载进程数
    '--max_samples_per_epoch', '65000',   # 每epoch采样6.5万条 (~5h/epoch, 总计~10h)

    # --- 日志 ---
    '--log_every', '10',                   # 每10步输出一次loss (更频繁)
]

# 覆盖 sys.argv 以传递参数给 trainer 的 argparse
sys.argv = [sys.argv[0]] + TRAINING_ARGS

print("=" * 80)
print(" BriLLM CTM PI Text-Only v5.2 — 0.4B LAUNCHER (Real Data)")
print(f"   Data: MOUNT_ROOT/.../v42_train_521gb/")
print(f"   Config: BS=8 x accum=2 | len=768 | bf16")
print(f"   Optimizations: TF32 + fused AdamW (compile disabled - caused NaN)")
print("=" * 80)

spec_trainer = importlib.util.spec_from_file_location(
    "trainer_textonly",
    os.path.join(BASE_DIR, "trainer", "train_v52_04b_textonly.py")
)
trainer_module = importlib.util.module_from_spec(spec_trainer)
sys.modules["trainer_textonly"] = trainer_module

print("\n[Load] Text-Only trainer module...")
try:
    spec_trainer.loader.exec_module(trainer_module)
    print(" OK Trainer loaded!")
    print("\n[Start] Training with REAL dataset...")
    trainer_module.main()
except Exception as e:
    print(f"[FAIL] {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
