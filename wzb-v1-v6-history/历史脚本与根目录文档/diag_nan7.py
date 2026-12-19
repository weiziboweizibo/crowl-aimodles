"""Diagnostic v7: Test GatedCumsum under BF16 (training precision)"""
import os, sys, torch, warnings
warnings.filterwarnings('ignore')
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

sys.path.insert(0, '/REDACTED_HOME/minimind-o-master')
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained('/REDACTED_HOME/minimind-o-master/model')
from model.model_v52_04b_textonly import MiniMindCTMBriLLM_TextOnly_04B, BriCTMTextOnly04BConfig

config = BriCTMTextOnly04BConfig(
    vocab_size=len(tok), hidden_size=480, sifu_hidden_size=120, num_layers=20,
    intermediate_size=1920, num_experts=6, num_experts_per_tok=2,
)
device = 'cuda'
model = MiniMindCTMBriLLM_TextOnly_04B(config).to(device)

# Get real tokenized data
text = "The quick brown fox jumps over the lazy dog. " * 3
enc = tok([text], max_length=256, truncation=True, padding='max_length', return_tensors='pt', add_special_tokens=False)
ids = enc['input_ids']
eos = torch.full((ids.size(0), 1), tok.eos_token_id, dtype=torch.long)
ids_s = torch.cat([ids[:, 1:], eos], dim=1)
if ids_s.size(1) < 256:
    pad = torch.full((ids_s.size(0), 256 - ids_s.size(1)), tok.pad_token_id, dtype=torch.long)
    ids_s = torch.cat([ids_s, pad], dim=1)
inp = ids_s.clone().to(device)

layer = model.layers[0]
gc = layer.gated_cumsum

print("=== Test A: FP32 (eval mode) ===")
model.eval()
with torch.no_grad():
    emb = model.word_embeddings(inp)
    pos = torch.arange(inp.size(1), device=device).unsqueeze(0)
    hidden = emb
    if hasattr(model, 'position_embeddings'):
        hidden = hidden + model.position_embeddings(pos)
    
    h_norm = layer.input_layernorm(hidden)
    s = layer.activation(layer.input_proj(h_norm))
    s_rope = layer.rope(s, pos)
    if layer.enable_dual_stream and layer.shared_encoder is not None and (layer.layer_idx % 2 == 0):
        tau_raw, _, _ = layer.shared_encoder(hidden, pos)
        s_time = layer.shared_evolver(s_rope, tau_raw)
    else:
        s_time = s_rope
    biased = s_time + layer.node_bias_base
    edge_W = layer.edge_weights
    signal = layer.activation(biased @ edge_W.mT + layer.edge_bias)
    
    cumulative = gc(signal)
    print(f"  GatedCumsum output: nan={torch.isnan(cumulative).any().item()}, inf={torch.isinf(cumulative).any().item()}")
    print(f"  mean={cumulative.mean():.8f}, max={cumulative.max():.8f}")

print("\n=== Test B: BF16 autocast (training mode) ===")
model.train()
with torch.cuda.amp.autocast(dtype=torch.bfloat16):
    emb = model.word_embeddings(inp)
    pos = torch.arange(inp.size(1), device=device).unsqueeze(0)
    hidden = emb
    if hasattr(model, 'position_embeddings'):
        hidden = hidden + model.position_embeddings(pos)
    
    h_norm = layer.input_layernorm(hidden)
    s = layer.activation(layer.input_proj(h_norm))
    s_rope = layer.rope(s, pos)
    if layer.enable_dual_stream and layer.shared_encoder is not None and (layer.layer_idx % 2 == 0):
        tau_raw, _, _ = layer.shared_encoder(hidden, pos)
        s_time = layer.shared_evolver(s_rope, tau_raw)
    else:
        s_time = s_rope
    biased = s_time + layer.node_bias_base
    edge_W = layer.edge_weights
    signal = layer.activation(biased @ edge_W.mT + layer.edge_bias)
    
    print(f"  Signal (BF16): dtype={signal.dtype}, mean={signal.mean():.8f}")
    
    # Step through GatedCumsum manually in BF16
    u = torch.sigmoid(gc.update_gate(signal))
    f = torch.sigmoid(gc.forget_gate(signal))
    print(f"  u: dtype={u.dtype}, mean={u.mean():.4f}")
    print(f"  f: dtype={f.dtype}, mean={f.mean():.4f}")
    
    f_log = torch.log(f.clamp(min=1e-6))
    print(f"  f_log: dtype={f_log.dtype}, min={f_log.min():.4f}")
    
    f_cumlog = torch.cumsum(f_log, dim=1)
    print(f"  f_cumlog at pos 127: {f_cumlog[0, 127].mean():.4f}")
    print(f"  f_cumlog at pos 200: {f_cumlog[0, 200].mean():.4f}")
    print(f"  f_cumlog at pos 255: {f_cumlog[0, 255].mean():.4f}")
    
    exp_fc = torch.exp(f_cumlog)
    exp_nan = torch.isnan(exp_fc).any().item()
    exp_inf = torch.isinf(exp_fc).any().item()
    print(f"  exp(f_cumlog): nan={exp_nan}, inf={exp_inf}, max={exp_fc.max() if not exp_inf else 'INF':.4e}")
    
    weighted = u * signal
    ratio = weighted * torch.exp(-f_cumlog.clamp(max=80))
    cumulative = torch.exp(f_cumlog) * ratio.cumsum(dim=1)
    c_nan = torch.isnan(cumulative).any().item()
    c_inf = torch.isinf(cumulative).any().item()
    print(f"  Final output: nan={c_nan}, inf={c_inf}")

print("\nDone!")
