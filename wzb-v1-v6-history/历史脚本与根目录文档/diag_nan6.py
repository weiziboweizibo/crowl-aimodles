"""Diagnostic v6: Verify GatedCumsum is the cause + test fix"""
import os, sys, torch, warnings, math
warnings.filterwarnings('ignore')
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

sys.path.insert(0, '/REDACTED_HOME/minimind-o-master')
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained('/REDACTED_HOME/minimind-o-master/model')
from model.model_v52_04b_textonly import MiniMindCTMBriLLM_TextOnly_04B, BriCTMTextOnly04BConfig, GatedCumsum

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

model.eval()
layer = model.layers[0]
gc = layer.gated_cumsum

with torch.no_grad():
    # Get signal input to GatedCumsum (same as diag_nan5 steps 1-7b)
    emb = model.word_embeddings(inp)
    pos = torch.arange(inp.size(1), device=device).unsqueeze(0)
    hidden = emb
    if hasattr(model, 'position_embeddings'):
        hidden = hidden + model.position_embeddings(pos)
    
    B, S, H = hidden.shape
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
    
    print(f"Signal shape={signal.shape}, mean={signal.mean():.6f}, std={signal.std():.4f}")
    print(f"Signal range: min={signal.min():.6f}, max={signal.max():.6f}")
    
    # Check what happens inside GatedCumsum step by step
    u = torch.sigmoid(gc.update_gate(signal))
    f = torch.sigmoid(gc.forget_gate(signal))
    
    print(f"\n--- GatedCumsum internals ---")
    print(f"update gate (u): mean={u.mean():.6f}, min={u.min():.6f}, max={u.max():.6f}")
    print(f"forget gate (f): mean={f.mean():.6f}, min={f.min():.6f}, max={f.max():.6f}")
    
    # Per-position analysis for first sample
    u_mean = u[0].mean(-1)  # (S,)
    f_mean = f[0].mean(-1)  # (S,)
    sig_mean = signal[0].mean(-1)  # (S,)
    
    print(f"\nPer-position stats (first 15 and around pos 127):")
    for i in list(range(15)) + [125, 126, 127, 128, 129, 130]:
        print(f"  pos {i:3d}: signal={sig_mean[i]:+.6f}  u={u_mean[i]:.4f}  f={f_mean[i]:.4f}")
    
    # The problematic operation
    f_log = torch.log(f.clamp(min=1e-6))
    f_cumlog = torch.cumsum(f_log, dim=1)
    
    print(f"\nf_log: mean={f_log.mean():.4f}, min={f_log.min():.2f}, max={f_log.max():.2f}")
    print(f"f_cumlog at key positions:")
    for i in [125, 126, 127, 128, 129, 130]:
        print(f"  pos {i}: cumlog={f_cumlog[0, i].mean():.4f}")
    
    exp_fc = torch.exp(f_cumlog)
    print(f"\nexp(f_cumlog): mean={exp_fc.mean():.4e}, max={exp_fc.max():.4e}")
    print(f"  Any inf? {torch.isinf(exp_fc).any().item()}")
    print(f"  Any nan? {torch.isnan(exp_fc).any().item()}")

print("\nDone!")
