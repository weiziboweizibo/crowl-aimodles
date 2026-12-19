"""Diagnostic v3: Confirm pad=0 causes NaN + find exact layer"""
import os, sys, torch, warnings
warnings.filterwarnings('ignore')
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

sys.path.insert(0, '/REDACTED_HOME/minimind-o-master')
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained('/REDACTED_HOME/minimind-o-master/model')
print(f"Vocab: {len(tok)}, pad={tok.pad_token_id}, eos={tok.eos_token_id}")

from model.model_v52_04b_textonly import MiniMindCTMBriLLM_TextOnly_04B, BriCTMTextOnly04BConfig

config = BriCTMTextOnly04BConfig(
    vocab_size=len(tok), hidden_size=480, sifu_hidden_size=120, num_layers=20,
    intermediate_size=1920, num_experts=6, num_experts_per_tok=2,
    rope_base=10000.0, use_moe=True, use_shared_expert=True,
    shared_expert_n_layers=2, capacity_factor=1.25,
    enable_overflow_reroute=True, aux_loss_weight=0.1,
    enable_dual_stream=True, enable_cmew=True, cmew_rank=4,
    gated_cumsum_init_forget_bias=1.0,
)

device = 'cuda'
model = MiniMindCTMBriLLM_TextOnly_04B(config).to(device)

# Get real tokenized data - use SHORT text to avoid OOM
text = "The quick brown fox jumps over the lazy dog. " * 3  # Shorter text
enc = tok([text], max_length=256, truncation=True, padding='max_length', return_tensors='pt', add_special_tokens=False)
ids = enc['input_ids']
eos = torch.full((ids.size(0), 1), tok.eos_token_id, dtype=torch.long)
ids_s = torch.cat([ids[:, 1:], eos], dim=1)
if ids_s.size(1) < 256:
    pad = torch.full((ids_s.size(0), 256 - ids_s.size(1)), tok.pad_token_id, dtype=torch.long)
    ids_s = torch.cat([ids_s, pad], dim=1)

inp_orig = ids_s.clone().to(device)
lbl = ids_s.clone().to(device)

print(f"\nOriginal: shape={inp_orig.shape}, range=[{inp_orig.min()},{inp_orig.max()}], zeros={(inp_orig==0).sum().item()}")

# === Test A: Original real data (should be NaN) ===
model.train()
with torch.cuda.amp.autocast(dtype=torch.bfloat16):
    out_a = model(input_ids=inp_orig, labels=lbl)
la = out_a.get('loss')
la_val = f"{la.item():.4f}" if la is not None else "None"
la_nan = torch.isnan(la).item() if la is not None else "N/A"
print(f"Test A (original with 0s): loss={la_val}, nan={la_nan}")

# === Test B: Replace 0 -> 1 ===
model.train()
inp_b = inp_orig.clone()
inp_b[inp_b == 0] = 1
lbl_b = lbl.clone(); lbl_b[lbl_b == 0] = 1
with torch.cuda.amp.autocast(dtype=torch.bfloat16):
    out_b = model(input_ids=inp_b, labels=lbl_b)
lb = out_b.get('loss')
lb_val = f"{lb.item():.4f}" if lb is not None else "None"
lb_nan = torch.isnan(lb).item() if lb is not None else "N/A"
print(f"Test B (0->1): loss={lb_val}, nan={lb_nan}")

# === Test C: Replace 0 -> random 1-15999 ===
model.train()
inp_c = inp_orig.clone()
rand_vals = torch.randint(1, len(tok), inp_c.shape, device=device)
inp_c[inp_orig == 0] = rand_vals[inp_orig == 0]
lbl_c = inp_c.clone()
with torch.cuda.amp.autocast(dtype=torch.bfloat16):
    out_c = model(input_ids=inp_c, labels=lbl_c)
lc = out_c.get('loss')
lc_val = f"{lc.item():.4f}" if lc is not None else "None"
lc_nan = torch.isnan(lc).item() if lc is not None else "N/A"
print(f"Test C (0->random): loss={lc_val}, nan={lc_nan}")

# === Test D: Layer-by-layer with original (find where NaN starts) ===
print("\n=== Layer-by-layer with real data (original) ===")
model.eval()
with torch.no_grad():
    emb = model.word_embeddings(inp_orig[:1])
    print(f"  Embedding: nan={torch.isnan(emb).any().item()}, mean={emb.mean().item():.6f}")

    pos = torch.arange(inp_orig.size(1), device=device).unsqueeze(0)
    hidden = emb
    if hasattr(model, 'position_embeddings'):
        hidden = hidden + model.position_embeddings(pos)

    for i, layer in enumerate(model.layers):
        lo = layer(hidden, position_ids=pos)
        hidden = lo[0] if isinstance(lo, tuple) else lo
        hn = torch.isnan(hidden).any().item()
        hi = torch.isinf(hidden).any().item()
        s = "NAN!" if hn else ("INF!" if hi else "OK")
        print(f"  L{i:02d}: {s} mean={hidden.mean().item():.6f} std={hidden.std().item():.4f} "
              f"min={hidden.min().item():.4f} max={hidden.max().item():.4f}")
        if hn or hi:
            # Show which positions are NaN
            nan_positions = torch.where(torch.isnan(hidden[0].mean(-1)))[0]
            if len(nan_positions) > 0:
                print(f"       First NaN at positions: {nan_positions[:10].tolist()}...")
            break

print("\nDone!")
