"""Diagnostic v5: Step-by-step inside L00 to find exact NaN source"""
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

# Use SHORT text to avoid OOM
text = "The quick brown fox jumps over the lazy dog. " * 3
enc = tok([text], max_length=256, truncation=True, padding='max_length', return_tensors='pt', add_special_tokens=False)
ids = enc['input_ids']
eos = torch.full((ids.size(0), 1), tok.eos_token_id, dtype=torch.long)
ids_s = torch.cat([ids[:, 1:], eos], dim=1)
if ids_s.size(1) < 256:
    pad = torch.full((ids_s.size(0), 256 - ids_s.size(1)), tok.pad_token_id, dtype=torch.long)
    ids_s = torch.cat([ids_s, pad], dim=1)

inp = ids_s.clone().to(device)

print(f"\nInput: shape={inp.shape}, range=[{inp.min()},{inp.max()}], zeros={(inp==0).sum().item()}")

model.eval()
layer = model.layers[0]  # L00

with torch.no_grad():
    # Step 1: Embedding
    emb = model.word_embeddings(inp)
    print(f"[1] Embedding: nan={torch.isnan(emb).any().item()}, mean={emb.mean().item():.6f}")

    # Position embedding
    pos = torch.arange(inp.size(1), device=device).unsqueeze(0)
    hidden = emb
    if hasattr(model, 'position_embeddings'):
        hidden = hidden + model.position_embeddings(pos)
        print(f"[1b] +PosEmb: nan={torch.isnan(hidden).any().item()}")

    # Now step through L00 manually
    B, S, H = hidden.shape
    residual = hidden

    # Step 2: input_layernorm
    h_norm = layer.input_layernorm(hidden)
    print(f"[2] LayerNorm: nan={torch.isnan(h_norm).any().item()}, mean={h_norm.mean():.6f}")

    # Step 3: input_proj + activation
    s = layer.activation(layer.input_proj(h_norm))
    print(f"[3] InputProj+Act: nan={torch.isnan(s).any().item()}, mean={s.mean():.6f}, std={s.std():.4f}")

    # Step 4: RoPE
    s_rope = layer.rope(s, pos)
    print(f"[4] RoPE: nan={torch.isnan(s_rope).any().item()}, mean={s_rope.mean():.6f}")

    # Step 5: Dual stream (if enabled)
    if layer.enable_dual_stream and layer.shared_encoder is not None and (layer.layer_idx % 2 == 0):
        tau_raw, _, _ = layer.shared_encoder(hidden, pos)
        s_time = layer.shared_evolver(s_rope, tau_raw)
        print(f"[5] DualStream: nan={torch.isnan(s_time).any().item()}")
    else:
        s_time = s_rope
        print(f"[5] No dual stream (skip)")

    # Step 6: node_bias
    biased = s_time + layer.node_bias_base
    print(f"[6] +Bias: nan={torch.isnan(biased).any().item()}, mean={biased.mean():.6f}")

    # Step 7: Edge weights (signal propagation)
    edge_W = layer.edge_weights
    signal_raw = biased @ edge_W.mT + layer.edge_bias
    print(f"[7a] SignalRaw (@edge_W): nan={torch.isnan(signal_raw).any().item()}, mean={signal_raw.mean():.6f}")
    
    signal = layer.activation(signal_raw)
    print(f"[7b] Signal+Act: nan={torch.isnan(signal).any().item()}, mean={signal.mean():.6f}, min={signal.min():.4f}, max={signal.max():.4f}")

    # Step 8: GatedCumsum (THE SUSPECT!)
    cumulative = layer.gated_cumsum(signal)
    c_nan = torch.isnan(cumulative).any().item()
    c_mean = f"{cumulative.mean():.6f}" if not c_nan else "NAN"
    print(f"[8] GatedCumsum: nan={c_nan}, mean={c_mean}")
    if c_nan:
        # Check per-position
        cum_mean_per_pos = cumulative[0].mean(-1)  # (S,)
        nan_pos = torch.where(torch.isnan(cum_mean_per_pos))[0]
        print(f"    NaN positions ({len(nan_pos)}): first10={nan_pos[:10].tolist()}")

    # Step 9: Fuse
    fused = cumulative + s_time
    print(f"[9] Fused: nan={torch.isnan(fused).any().item()}")

    # Step 10: Concat + Gate
    concat = torch.cat([fused, s_time], dim=-1)
    gate = torch.sigmoid(layer.gate_proj(concat).squeeze(-1) + layer.gate_bias)
    sifu_fused = gate.unsqueeze(-1) * fused + (1 - gate.unsqueeze(-1)) * s_time
    print(f"[10] SiFu Gate: nan={torch.isnan(sifu_fused).any().item()}")

    # Step 11: Output proj
    output = layer.output_proj(sifu_fused) + residual
    print(f"[11] Output+Res: nan={torch.isnan(output).any().item()}")

    # Step 12: MLP
    post_norm = layer.post_layernorm(output)
    mlp_out, aux_loss = layer.mlp(post_norm)
    mlp_nan = torch.isnan(mlp_out).any().item()
    print(f"[12] MLP: nan={mlp_nan}")
    if mlp_nan:
        print("    >>> NaN caused by MLP! Checking MoE internals...")
        # Check MoE router
        router_in_flat = post_norm.view(B*S, H)
        router_logits = layer.mlp.router(router_in_flat)
        print(f"    Router logits: nan={torch.isnan(router_logits).any().item()}")
        
print("\nDone!")
