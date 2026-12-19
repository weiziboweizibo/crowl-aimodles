"""Diagnostic v2: Find NaN source with 16K tokenizer + real data"""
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

def fmt(v):
    if v is None: return "None"
    return f"{v.item():.6f}"

def isnan(t):
    if t is None: return "N/A"
    return str(torch.isnan(t).item())

# === Test 1: Random data ===
print("\n=== Test 1: Random input_ids ===")
model.train()
inp1 = torch.randint(1, len(tok), (2, 64), device=device)
with torch.cuda.amp.autocast(dtype=torch.bfloat16):
    out1 = model(input_ids=inp1, labels=inp1)
print(f"  loss={fmt(out1.get('loss'))}, nan={isnan(out1.get('loss'))}")

# === Test 2: Real text via tokenizer ===
print("\n=== Test 2: Real text tokenized ===")
model.train()
test_texts = ["Hello world", "This is a test of the new tokenizer with longer content"]
enc = tok(test_texts, max_length=128, truncation=True, padding=True, return_tensors='pt', add_special_tokens=False)
input_ids = enc['input_ids']
eos_col = torch.full((input_ids.size(0), 1), tok.eos_token_id, dtype=torch.long)
ids_shifted = torch.cat([input_ids[:, 1:], eos_col], dim=1)
max_len = 128
if ids_shifted.size(1) < max_len:
    pad = torch.full((ids_shifted.size(0), max_len - ids_shifted.size(1)), tok.pad_token_id, dtype=torch.long)
    ids_shifted = torch.cat([ids_shifted, pad], dim=1)
labels = ids_shifted.clone()
inp2 = ids_shifted.to(device)
lbl2 = labels.to(device)

print(f"  Shape: {inp2.shape}, range=[{inp2.min()},{inp2.max()}]")
with torch.cuda.amp.autocast(dtype=torch.bfloat16):
    out2 = model(input_ids=inp2, labels=lbl2)
print(f"  loss={fmt(out2.get('loss'))}, nan={isnan(out2.get('loss'))}, text_loss={fmt(out2.get('text_loss'))}")

# === Test 3: Long text at len=768 ===
print("\n=== Test 3: Real text len=768 ===")
model.train()
long_text = ("The quick brown fox jumps over the lazy dog. Machine learning is a subset of artificial intelligence. "
             "Natural language processing enables computers to understand human language. ") * 10
enc3 = tok([long_text], max_length=768, truncation=True, padding='max_length', return_tensors='pt',
            add_special_tokens=False)
ids3 = enc3['input_ids']
# Shift left + append EOS (like collator does)
eos3 = torch.full((ids3.size(0), 1), tok.eos_token_id, dtype=torch.long)
ids3s = torch.cat([ids3[:, 1:], eos3], dim=1)
if ids3s.size(1) < 768:
    pad3 = torch.full((ids3s.size(0), 768 - ids3s.size(1)), tok.pad_token_id, dtype=torch.long)
    ids3s = torch.cat([ids3s, pad3], dim=1)
lbl3 = ids3s.clone().to(device)
inp3 = ids3s.to(device)

print(f"  Shape: {inp3.shape}, range=[{inp3.min()},{inp3.max()}], zeros={int((inp3==0).sum())}")
with torch.cuda.amp.autocast(dtype=torch.bfloat16):
    out3 = model(input_ids=inp3, labels=lbl3)
l3 = out3.get('loss')
print(f"  loss={fmt(l3)}, nan={isnan(l3)}")
if l3 is not None and not torch.isnan(l3):
    l3.backward()
    print("  backward OK")

# === Test 4: BS=3 like training ===
print("\n=== Test 4: BS=3, len=768 (exact training config) ===")
model.train()
texts4 = [
    "The quick brown fox jumps over the lazy dog. " * 15,
    "Machine learning models require large amounts of training data for good performance.",
    "Neural networks consist of layers of interconnected nodes that process information.",
]
enc4 = tok(texts4, max_length=768, truncation=True, padding='max_length', return_tensors='pt', add_special_tokens=False)
ids4 = enc4['input_ids']
eos4 = torch.full((ids4.size(0), 1), tok.eos_token_id, dtype=torch.long)
ids4s = torch.cat([ids4[:, 1:], eos4], dim=1)
if ids4s.size(1) < 768:
    pad4 = torch.full((ids4s.size(0), 768 - ids4s.size(1)), tok.pad_token_id, dtype=torch.long)
    ids4s = torch.cat([ids4s, pad4], dim=1)
lbl4 = ids4s.clone().to(device)
inp4 = ids4s.to(device)

print(f"  Shape: {inp4.shape}, range=[{inp4.min()},{inp4.max()}]")
with torch.cuda.amp.autocast(dtype=torch.bfloat16):
    out4 = model(input_ids=inp4, labels=lbl4)
l4 = out4.get('loss')
print(f"  loss={fmt(l4)}, nan={isnan(l4)}")
if l4 is not None and not torch.isnan(l4):
    l4.backward()
    print("  backward OK")

# === Test 5: Layer-by-layer with real data ===
print("\n=== Test 5: Layer-by-layer (real text) ===")
model.eval()
with torch.no_grad():
    emb = model.tok_embeddings(inp4[:1])
    print(f"  Emb: shape={emb.shape}, nan={torch.isnan(emb).any().item()}, mean={emb.mean().item():.4f}")

    pos = torch.arange(inp4.size(1), device=device).unsqueeze(0)
    hidden = emb
    if hasattr(model, 'position_embeddings'):
        hidden = hidden + model.position_embeddings(pos)

    for i, layer in enumerate(model.layers):
        lo = layer(hidden, position_ids=pos)
        hidden = lo[0] if isinstance(lo, tuple) else lo
        hn = torch.isnan(hidden).any().item()
        hi = torch.isinf(hidden).any().item()
        s = "NAN!" if hn else ("INF!" if hi else "OK")
        print(f"  L{i:02d}: {s} mean={hidden.mean().item():.6f} std={hidden.std().item():.4f}")
        if hn or hi:
            break

print("\nDone!")
