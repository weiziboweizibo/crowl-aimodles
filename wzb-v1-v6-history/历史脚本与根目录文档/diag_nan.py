"""Quick diagnostic: test model forward pass with real data to find NaN source"""
import os, sys, torch, warnings
warnings.filterwarnings('ignore')
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

sys.path.insert(0, '/REDACTED_HOME/minimind-o-master')
from transformers import AutoTokenizer

print("Loading tokenizer...")
tok = AutoTokenizer.from_pretrained('/REDACTED_HOME/minimind-o-master/model')
print(f"Vocab: {len(tok)}, pad={tok.pad_token_id}, eos={tok.eos_token_id}, unk={tok.unk_token_id}")

# Load model
from model.model_v52_04b_textonly import MiniMindCTMBriLLM_TextOnly_04B, BriCTMTextOnly04BConfig
config = BriCTMTextOnly04BConfig(
    vocab_size=len(tok),
    hidden_size=480,
    sifu_hidden_size=120,
    num_layers=20,
    intermediate_size=1920,
    num_experts=6,
    num_experts_per_tok=2,
    rope_base=10000.0,
    use_moe=True,
    use_shared_expert=True,
    shared_expert_n_layers=2,
    capacity_factor=1.25,
    enable_overflow_reroute=True,
    aux_loss_weight=0.1,
    enable_dual_stream=True,
    enable_cmew=True,
    cmew_rank=4,
    gated_cumsum_init_forget_bias=1.0,
)

device = 'cuda'
model = MiniMindCTMBriLLM_TextOnly_04B(config).to(device)
model.eval()
print("Model loaded OK")

# Test 1: Fake random data (should work)
print("\n=== Test 1: Random input_ids ===")
inp1 = torch.randint(1, len(tok), (2, 64), device=device)
with torch.no_grad():
    out1 = model(input_ids=inp1, labels=inp1)
l1 = out1.get('loss')
tl1 = out1.get('text_loss')
al1 = out1.get('aux_loss')
print(f"  Random inp: loss={l1}, text_loss={tl1}, aux_loss={al1}")
if l1 is not None:
    print(f"  loss value: {l1.item():.6f}, is_nan: {torch.isnan(l1).item()}, is_inf: {torch.isinf(l1).item()}")

# Test 2: Real text tokenized
print("\n=== Test 2: Real text ===")
test_texts = ["Hello world", "The quick brown fox jumps over the lazy dog"]
enc = tok(test_texts, max_length=64, truncation=True, padding=True, return_tensors='pt')
inp2 = enc['input_ids'].to(device)
print(f"  Token IDs sample: {inp2[0,:20].tolist()}")
print(f"  Min/Max ID: {inp2.min().item()}/{inp2.max().item()}, zeros: {(inp2==0).sum().item()}")

with torch.no_grad():
    out2 = model(input_ids=inp2, labels=inp2)
l2 = out2.get('loss')
tl2 = out2.get('text_loss')
print(f"  Real text: loss={l2}, text_loss={tl2}")
if l2 is not None:
    print(f"  loss value: {l2.item():.6f}, is_nan: {torch.isnan(l2).item()}, is_inf: {torch.isinf(l2).item()}")

# Test 3: Check per-layer outputs
print("\n=== Test 3: Layer-by-layer check (fake data) ===")
inp3 = torch.randint(1, len(tok), (1, 32), device=device)
with torch.no_grad():
    # Embedding
    emb = model.tok_embeddings(inp3)
    print(f"  Embedding: shape={emb.shape}, min={emb.min().item():.4f}, max={emb.max().item():.4f}, has_nan={torch.isnan(emb).any().item()}")
    
    pos = torch.arange(32, device=device).unsqueeze(0)
    hidden = emb + model.position_embeddings(pos) if hasattr(model, 'position_embeddings') else emb
    
    for i, layer in enumerate(model.layers):
        hidden = layer(hidden, position_ids=pos)[0] if isinstance(layer(hidden, position_ids=pos), tuple) else layer(hidden, position_ids=pos)
        has_nan = torch.isnan(hidden).any().item()
        has_inf = torch.isinf(hidden).any().item()
        if has_nan or has_inf:
            print(f"  Layer {i}: NAN/INF detected! nan={has_nan} inf={has_inf}")
            break
        if i < 3 or i % 5 == 0:
            print(f"  Layer {i}: OK, mean={hidden.mean().item():.4f}, std={hidden.std().item():.4f}")
    
    print(f"  Final hidden: mean={hidden.mean().item():.4f}, nan={torch.isnan(hidden).any().item()}")

print("\nDone!")
