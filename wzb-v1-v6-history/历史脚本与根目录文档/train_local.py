"""本地训练脚本（RTX 4060 8GB 验证用）。

用本地 WZB-MODLE 数据集 + 128K tokenizer 训练 CrowL-Nano。
数据源：sft_t2a.parquet（124.9 万行对话，全英文）+ sft_i2t.parquet（290 万行）
用途：验证训练链路、速度、loss 下降（正式训练在服务器 4080S）。

用法: python train_local.py [max_samples] [steps_budget]
"""
import json
import os
import sys
import time
from pathlib import Path

# 必须在 import torch 前设置（cu118 OMP 双重加载崩溃）
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import pyarrow.parquet as pq
import torch

BASE = Path(__file__).resolve().parent  # legacy/WZB-MODLE
sys.path.insert(0, str(BASE / "minimind-o-master"))
sys.path.insert(0, str(BASE / "minimind-o-master" / "model"))

# 用 importlib 按文件路径加载（model 包 import 依赖多，直接包导入易失败）
import importlib.util

_MODEL_PY = BASE / "minimind-o-master" / "model" / "model_crowl_nano_v61.py"
_spec = importlib.util.spec_from_file_location("model_crowl_nano_v61", _MODEL_PY)
_m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_m)
CrowLNano = _m.CrowLNano
CrowLNanoConfig = _m.CrowLNanoConfig
count_params = _m.count_params

TOK_PATH = str(BASE / "tokenizer_128k.json")
DATA_T2A = str(BASE / "数据集" / "sft_t2a.parquet")
DATA_I2T = str(BASE / "数据集" / "sft_i2t.parquet")
CACHE = str(BASE / "_local_cache_ids.npz")

MAX_LEN = 256


def load_tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(TOK_PATH)


def build_cache(max_samples: int):
    """从两个 parquet 抽取对话文本并 tokenize（row-group 读取，避免大文件 slice 慢）"""
    if os.path.exists(CACHE):
        print(f"[data] 加载缓存 {CACHE}")
        return np.load(CACHE, allow_pickle=True)["ids"].tolist()

    tok = load_tokenizer()
    ids_list = []
    t0 = time.time()
    for src, target in [(DATA_T2A, max_samples // 2), (DATA_I2T, max_samples // 2)]:
        if len(ids_list) >= max_samples:
            break
        pf = pq.ParquetFile(src)
        n_rg = pf.metadata.num_row_groups
        print(f"[data] {Path(src).name}: {pf.metadata.num_rows} 行 / {n_rg} RG")
        rg_order = np.random.default_rng(42).permutation(n_rg)
        for rg in rg_order:
            if len(ids_list) >= target:
                break
            try:
                tbl = pf.read_row_group(int(rg), columns=["conversations"])
            except Exception:
                continue
            for row in tbl.column("conversations").to_pylist():
                if len(ids_list) >= target:
                    break
                raw = row
                try:
                    msgs = json.loads(raw) if isinstance(raw, str) else raw
                except Exception:
                    continue
                parts = []
                for m in msgs[:8]:
                    c = str(m.get("content", "")).strip() if isinstance(m, dict) else ""
                    if c:
                        parts.append(c)
                text = " ".join(parts)
                if len(text) < 30:
                    continue
                ids_list.append([1] + tok.encode(text[:4000]).ids[: MAX_LEN - 2] + [2])
            if len(ids_list) % 50000 == 0:
                print(f"[data]  {len(ids_list)} 条 ({time.time()-t0:.0f}s)")
    np.savez_compressed(CACHE, ids=np.array(ids_list, dtype=object))
    print(f"[data] 缓存完成: {len(ids_list)} 条")
    return ids_list


def train(max_samples: int, total_steps: int, batch_size: int, grad_accum: int, expert_act: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] 设备: {device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'})")

    ids_list = build_cache(max_samples)
    print(f"[train] 语料 {len(ids_list)} 条")

    cfg = CrowLNanoConfig(vocab_size=131072, expert_act=expert_act)
    model = CrowLNano(cfg).to(device)
    n_params = count_params(model)
    print(f"[train] 模型参数: {n_params/1e6:.1f}M (expert_act={expert_act})")

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    warmup = 50
    log_every = 5
    global_step = 0
    t_start = time.time()

    def get_lr(step):
        if step < warmup:
            return 3e-4 * step / max(1, warmup)
        progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return 3e-4 * 0.5 * (1 + math_cos(progress * math.pi))

    rng = np.random.default_rng(42)
    for epoch in range(3):
        order = rng.permutation(len(ids_list))
        running_loss = 0.0
        n_batches = 0
        optimizer.zero_grad()
        for bi in range(0, len(order), batch_size):
            if global_step >= total_steps:
                break
            batch_idx = order[bi: bi + batch_size]
            batch = [ids_list[i] for i in batch_idx]
            max_b = min(MAX_LEN, max(len(x) for x in batch))
            input_ids = torch.zeros(len(batch), max_b, dtype=torch.long, device=device)
            labels = torch.full((len(batch), max_b), -100, dtype=torch.long, device=device)
            for j, x in enumerate(batch):
                ln = min(len(x), max_b)
                input_ids[j, :ln] = torch.tensor(x[:ln], dtype=torch.long)
                labels[j, 1:ln] = torch.tensor(x[1:ln], dtype=torch.long)

            out = model(input_ids, labels=labels)
            loss = out["loss"] / grad_accum
            loss.backward()
            running_loss += loss.item() * grad_accum
            n_batches += 1

            if (bi // batch_size + 1) % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                for pg in optimizer.param_groups:
                    pg["lr"] = get_lr(global_step)
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1
                if global_step % log_every == 0 or global_step == 1:
                    avg_loss = running_loss / n_batches
                    elapsed = time.time() - t_start
                    tokens = global_step * batch_size * grad_accum * max_b
                    tps = tokens / max(0.1, elapsed)
                    vram = torch.cuda.memory_allocated() / 1e9 if device.type == "cuda" else 0
                    print(f"[train] step {global_step}/{total_steps} | loss {avg_loss:.4f} "
                          f"| lr {get_lr(global_step):.2e} | {tps:.0f} tok/s | VRAM {vram:.1f}GB")
            if global_step >= total_steps:
                break
        # epoch 结束保存
        if global_step > 0:
            ckpt = str(BASE / f"_crowl_nano_local_ep{epoch+1}.pt")
            torch.save({"model": model.state_dict(), "config": cfg.__dict__,
                        "step": global_step}, ckpt)
            print(f"[train] 已保存: {ckpt}")
        if global_step >= total_steps:
            break

    elapsed = time.time() - t_start
    print(f"[done] {global_step} steps / {elapsed:.0f}s = {global_step/max(0.1,elapsed)*60:.1f} step/min")


def math_cos(x):
    import math
    return math.cos(x)


if __name__ == "__main__":
    max_s = int(sys.argv[1]) if len(sys.argv) > 1 else 80000   # 数据条数
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 40       # 训练步数
    bs = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    ga = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    act = sys.argv[5] if len(sys.argv) > 5 else "swiglu"
    train(max_s, steps, bs, ga, act)
