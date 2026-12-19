import torch
import sys
import time
sys.path.insert(0, "/REDACTED_HOME/minimind-o-master")
from model.model_v52_04b_textonly import BriCTMTextOnly04BConfig, MiniMindCTMBriLLM_TextOnly_04B

config = BriCTMTextOnly04BConfig()
bs = 4

print("=== Extended VRAM Test (BS=4, target ~15GB) ===\n")
print(f"{'len':>6} | {'VRAM':>8} | {'Time':>8} | {'it/s':>7} | {'Loss':>7}")
print("-" * 55)

for test_len in [1024, 1280, 1536, 1792, 2048, 2560, 3072, 3584, 4096]:
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        m = MiniMindCTMBriLLM_TextOnly_04B(config).cuda().half()
        m.train()
        ids = torch.randint(0, config.vocab_size, (bs, test_len)).cuda()
        lbl = ids.clone()
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            res = m(ids, lbl)
            res['loss'].backward()
        torch.cuda.synchronize()
        dt = time.time() - t0
        vram_gb = torch.cuda.max_memory_allocated() / 1024 ** 3
        it_s = 1 / dt if dt > 0 else 0
        loss_val = res['loss'].item()
        print(f"{test_len:6d} | {vram_gb:7.2f} GB | {dt*1000:7.1f}ms | {it_s:6.2f}   | {loss_val:7.4f}")
        m.zero_grad(set_to_none=True)
        del m, res, ids, lbl
        torch.cuda.empty_cache()
    except torch.cuda.OutOfMemoryError:
        peak = torch.cuda.max_memory_allocated() / 1024 ** 3
        print(f"{test_len:6d} | OOM @ {peak:.1f}GB")
        torch.cuda.empty_cache()
        break
    except Exception as e:
        print(f"{test_len:6d} | ERROR: {type(e).__name__}: {str(e)[:80]}")
        torch.cuda.empty_cache()
