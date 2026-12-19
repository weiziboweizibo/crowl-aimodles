#!/usr/bin/env python3
"""诊断真实数据的 'too many values to unpack' 错误"""
import sys
sys.path.insert(0, '/REDACTED_HOME/minimind-o-master')
import torch

print("=" * 70)
print("🔍 Real Data Bug Diagnosis")
print("=" * 70)

# Step 1: 真实数据集
print("\n[Step 1] Loading real dataset...")
from dataset.cached_omni_dataset import CachedOmniDataset
from transformers import AutoTokenizer
from trainer.train_v52_3b import collate_fn

tok = AutoTokenizer.from_pretrained('./model')
ds = CachedOmniDataset('./dataset/sft_a2a.parquet', tok, './dataset/audio_cache', 350)
item = ds[0]

print(f"  Item type: {type(item).__name__}, length: {len(item)}")
for i, v in enumerate(item):
    if hasattr(v, 'shape'):
        print(f"    [{i}] {type(v).__name__}: shape={v.shape}")
    elif v is not None:
        print(f"    [{i}] {type(v).__name__}: {v}")
    else:
        print(f"    [{i}] None")

# Step 2: 测试 collate_fn
print("\n[Step 2] Testing collate_fn with real data...")
items = [ds[i] for i in range(8)]
batch = collate_fn(items)

if batch is None:
    print("  ❌ collate_fn returned None!")
    # 手动检查为什么
    print("\n  Checking each item...")
    for idx, it in enumerate(items[:3]):
        print(f"    Item[{idx}]: type={type(it).__name__}, len={len(it) if hasattr(it,'__len__') else 'N/A'}")
        if isinstance(it, (tuple, list)) and len(it) >= 3:
            print(f"      [0] type={type(it[0]).__name__}, shape={it[0].shape if hasattr(it[0],'shape') else 'N/A'}")
            print(f"      [1] type={type(it[1]).__name__}, shape={it[1].shape if hasattr(it[1],'shape') else 'N/A'}")
            print(f"      [2] type={type(it[2]).__name__}, shape={it[2].shape if hasattr(it[2],'shape') else 'N/A'}")
else:
    print(f"  ✅ Batch created!")
    for k, v in batch.items():
        print(f"    [{k}] shape={v.shape}")

# Step 3: 模型输出
print("\n[Step 3] Testing model output format...")
from model.model_v52_3b import MiniMindDSBriLLMOmniV52_3B_SegmentedLoop, BriCTMV52_3BConfig

config = BriCTMV52_3BConfig(
    vocab_size=6400, hidden_size=512, intermediate_size=2048,
    num_attention_heads=16, num_key_value_heads=4, num_experts=8,
    prelude_layers=1, talker_layers=31, total_static_depth=32, audio_vocab_size=1025
)
model = MiniMindDSBriLLMOmniV52_3B_SegmentedLoop(config).cuda().bfloat16()
model.eval()

if batch is not None:
    input_ids = batch['input_ids'].cuda()
    labels = batch['labels'].cuda()
    audio_labels = batch['audio_labels'].cuda()

    with torch.no_grad():
        outputs = model(input_ids=input_ids, labels=labels, audio_labels=audio_labels)

    print(f"  Output type: {type(outputs).__name__}")
    if isinstance(outputs, dict):
        print(f"  Keys: {list(outputs.keys())}")
        for k, v in outputs.items():
            if hasattr(v, 'shape'):
                val = v.item() if v.numel() == 1 else f'tensor{v.shape}'
                print(f"    [{k}] {val}")
            else:
                print(f"    [{k}] {v}")
    elif isinstance(outputs, (tuple, list)):
        print(f"  Length: {len(outputs)} ⚠️ THIS MAY CAUSE THE BUG!")
        for i, v in enumerate(outputs):
            if hasattr(v, 'shape'):
                print(f"    [{i}] shape={v.shape}")
            else:
                print(f"    [{i}] {type(v).__name__}={v}")

# Step 4: 模拟训练循环中的完整逻辑
print("\n[Step 4] Simulating full training step...")
if batch is not None:
    model.train()
    
    try:
        outputs = model(input_ids=input_ids.cuda(), labels=labels.cuda(), audio_labels=audio_labels.cuda())
        
        # 训练脚本中的代码
        loss = outputs.get('loss', None) if isinstance(outputs, dict) else None
        text_loss = outputs.get('text_loss', torch.tensor(0))
        audio_loss = outputs.get('audio_loss', torch.tensor(0))
        
        print(f"  ✅ Loss extraction OK")
        print(f"     loss={loss}, text_loss={text_loss.item()}, audio_loss={audio_loss.item()}")
        
    except Exception as e:
        import traceback
        print(f"  ❌ Error: {e}")
        traceback.print_exc()

print("\n✅ Done")
