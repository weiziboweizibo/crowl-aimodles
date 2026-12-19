#!/usr/bin/env python3
"""诊断 3B 训练的 'too many values to unpack' 错误"""
import sys
sys.path.insert(0, '/REDACTED_HOME/minimind-o-master')
import torch

print("=" * 70)
print("🔍 3B Training Bug Diagnosis")
print("=" * 70)

# Step 1: 测试 collate_fn 输出格式
print("\n[Step 1] Testing collate_fn output format...")
from trainer.train_v52_3b import FakeDataset, collate_fn
from torch.utils.data import DataLoader

fake_ds = FakeDataset(6400, 350, num_samples=16)
loader = DataLoader(fake_ds, batch_size=4, collate_fn=collate_fn)
batch = next(iter(loader))

print(f"  Batch type: {type(batch).__name__}")
if isinstance(batch, dict):
    print(f"  Batch keys: {list(batch.keys())}")
    for k, v in batch.items():
        print(f"    [{k}] shape={v.shape}, dtype={v.dtype}")

# Step 2: 模拟训练循环中的解包
print("\n[Step 2] Simulating training loop unpacking...")
device = 'cuda'
try:
    input_ids = batch['input_ids'].to(device, non_blocking=True)
    labels = batch['labels'].to(device, non_blocking=True)
    audio_labels = batch['audio_labels'].to(device, non_blocking=True)
    print(f"  ✅ Data moved to GPU successfully")
    print(f"    input_ids: {input_ids.shape}")
    print(f"    labels: {labels.shape}")
    print(f"    audio_labels: {audio_labels.shape}")
except Exception as e:
    print(f"  ❌ Error moving data: {e}")

# Step 3: 测试模型 forward 输出
print("\n[Step 3] Testing model forward pass...")
from model.model_v52_3b import MiniMindDSBriLLMOmniV52_3B_SegmentedLoop, BriCTMV52_3BConfig

config = BriCTMV52_3BConfig(
    vocab_size=6400,
    hidden_size=512,
    intermediate_size=2048,
    num_attention_heads=16,
    num_key_value_heads=4,
    num_experts=8,
    prelude_layers=1,
    talker_layers=31,
    total_static_depth=32,
    audio_vocab_size=1025,
)

model = MiniMindDSBriLLMOmniV52_3B_SegmentedLoop(config).cuda().bfloat16()
model.eval()

with torch.no_grad():
    outputs = model(input_ids=input_ids, labels=labels, audio_labels=audio_labels)

print(f"  Output type: {type(outputs).__name__}")
if isinstance(outputs, dict):
    print(f"  Output keys: {list(outputs.keys())}")
    for k, v in outputs.items():
        if hasattr(v, 'shape'):
            print(f"    [{k}] shape={v.shape}, value={v.item() if v.numel()==1 else 'tensor'}")
        else:
            print(f"    [{k}] {type(v).__name__}={v}")
elif isinstance(outputs, (tuple, list)):
    print(f"  Output length: {len(outputs)}")
    for i, v in enumerate(outputs):
        if hasattr(v, 'shape'):
            print(f"    [{i}] shape={v.shape}")
        else:
            print(f"    [{i}] {type(v).__name__}={v}")

# Step 4: 检查 outputs.get('loss') 和其他解包
print("\n[Step 4] Checking loss extraction and unpacking...")
loss = outputs.get('loss', None) if isinstance(outputs, dict) else None
text_loss = outputs.get('text_loss', torch.tensor(0)) if isinstance(outputs, dict) else torch.tensor(0)
audio_loss = outputs.get('audio_loss', torch.tensor(0)) if isinstance(outputs, dict) else torch.tensor(0)

print(f"  loss: {loss}")
print(f"  text_loss: {text_loss.item() if hasattr(text_loss, 'item') else text_loss}")
print(f"  audio_loss: {audio_loss.item() if hasattr(audio_loss, 'item') else audio_loss}")

# Step 5: 用真实数据集测试
print("\n[Step 5] Testing with REAL dataset (first item)...")
from dataset.cached_omni_dataset import CachedOmniDataset
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained('./model')
ds = CachedOmniDataset('./dataset/sft_a2a.parquet', tok, './dataset/audio_cache', 350)
real_item = ds[0]

print(f"  Real item type: {type(real_item).__name__}")
print(f"  Real item length: {len(real_item)}")

if isinstance(real_item, (tuple, list)):
    for i, v in enumerate(real_item):
        if hasattr(v, 'shape'):
            print(f"    [{i}] {type(v).__name__}: shape={v.shape}")
        elif v is not None:
            print(f"    [{i}] {type(v).__name__}: {v}")
        else:
            print(f"    [{i}] None")

# Step 6: 测试真实数据的 collate_fn
print("\n[Step 6] Testing real data through collate_fn...")
real_items = [ds[i] for i in range(8)]
real_batch = collate_fn(real_items)

if real_batch is not None:
    print(f"  ✅ Real batch created successfully")
    print(f"  Batch type: {type(real_batch).__name__}")
    if isinstance(real_batch, dict):
        for k, v in real_batch.items():
            print(f"    [{k}] shape={v.shape}")
else:
    print(f"  ❌ collate_fn returned None!")

# Step 7: 完整 forward + backward 模拟
print("\n[Step 7] Full training step simulation (forward + loss extraction)...")
if real_batch is not None:
    try:
        input_ids = real_batch['input_ids'].cuda()
        labels = real_batch['labels'].cuda()
        audio_labels = real_batch['audio_labels'].cuda()

        model.train()
        outputs = model(input_ids=input_ids, labels=labels, audio_labels=audio_labels)

        # 这里是关键！检查训练脚本中的解包逻辑
        print(f"  Model outputs type: {type(outputs).__name__}")

        if isinstance(outputs, (tuple, list)):
            print(f"  ⚠️ WARNING: Model returns tuple/list, not dict!")
            print(f"     Length: {len(outputs)}")
            # 尝试解包3个值 - 这就是报错的地方！
            try:
                a, b, c = outputs[:3]
                print(f"  Unpack 3 values OK: a={type(a)}, b={type(b)}, c={type(c)}")
            except ValueError as e:
                print(f"  ❌ ERROR unpacking 3 values: {e}")
                print(f"     This is the BUG location!")
        elif isinstance(outputs, dict):
            loss = outputs.get('loss', None)
            print(f"  ✅ Dict format, loss={loss}")

        # 检查是否有其他地方解包
        text_loss_val = outputs.get('text_loss', torch.tensor(0))
        audio_loss_val = outputs.get('audio_loss', torch.tensor(0))
        print(f"  text_loss={text_loss_val.item()}, audio_loss={audio_loss_val.item()}")

    except Exception as e:
        import traceback
        print(f"  ❌ Full step error: {e}")
        traceback.print_exc()

print("\n" + "=" * 70)
print("✅ Diagnosis Complete")
print("=" * 70)
