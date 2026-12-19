"""Diagnostic: find NaN source in TRAINING mode with compile + bf16"""
import os, sys, torch, warnings
warnings.filterwarnings('ignore')
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

sys.path.insert(0, '/REDACTED_HOME/minimind-o-master')
from transformers import AutoTokenizer

print("Loading tokenizer...")
tok = AutoTokenizer.from_pretrained('/REDACTED_HOME/minimind-o-master/model')
print(f"Vocab: {len(tok)}, pad={tok.pad_token_id}, eos={tok.eos_token_id}")

from model.model_v52_04b_textonly import MiniMindCTMBriLLM_TextOnly_04B, BriCTMTextOnly04BConfig

config = BriCTMTextOnly04BConfig(
    vocab_size=len(tok),
    hidden_size=480, sifu_hidden_size=120, num_layers=20,
    intermediate_size=1920, num_experts=6, num_experts_per_tok=2,
    rope_base=10000.0, use_moe=True, use_shared_expert=True,
    shared_expert_n_layers=2, capacity_factor=1.25,
    enable_overflow_reroute=True, aux_loss_weight=0.1,
    enable_dual_stream=True, enable_cmew=True, cmew_rank=4,
    gated_cumsum_init_forget_bias=1.0,
)

device = 'cuda'
model = MiniMindCTMBriLLM_TextOnly_04B(config).to(device)

# Test A: Training mode, NO compile, NO autocast
print("\n=== Test A: train mode, fp32, no compile ===")
model.train()
inp = torch.randint(1, len(tok), (2, 64), device=device)
out = model(input_ids=inp, labels=inp)
loss = out.get('loss')
print(f"  loss={loss.item() if loss is not None else None}, nan={torch.isnan(loss).item() if loss is not None else 'N/A'}")

# Test B: Training mode, BF16 autocast, NO compile
print("\n=== Test B: train mode, bf16 autocast, no compile ===")
with torch.cuda.amp.autocast(dtype=torch.bfloat16):
    out2 = model(input_ids=inp, labels=inp)
loss2 = out2.get('loss')
print(f"  loss={loss2.item() if loss2 is not None else None}, nan={torch.isnan(loss2).item() if loss2 is not None else 'N/A'}")

# Test C: Training mode, BF16, WITH backward
print("\n=== Test C: train mode, bf16 + backward ===")
model.zero_grad()
with torch.cuda.amp.autocast(dtype=torch.bfloat16):
    out3 = model(input_ids=inp, labels=inp)
loss3 = out3.get('loss')
if loss3 is not None:
    print(f"  before backward: loss={loss3.item():.6f}, nan={torch.isnan(loss3).item()}")
    loss3.backward()
    # Check gradients for NaN
    has_nan_grad = False
    for n, p in model.named_parameters():
        if p.grad is not None and torch.isnan(p.grad).any():
            print(f"  NAN grad in: {n}")
            has_nan_grad = True
            break
    if not has_nan_grad:
        print("  Gradients OK (no NaN)")
    
# Test D: Training mode, BF16, compile (like actual training)
print("\n=== Test D: train mode, bf16 + torch.compile ===")
import torch._inductor.config as iconfig
iconfig.triton.cudagraph_skip_dynamic_graphs = True

model_d = MiniMindCTMBriLLM_TextOnly_04B(config).to(device)
model_d.train()
model_d = torch.compile(model_d, mode="reduce-overhead", dynamic=True, fullgraph=False)
print("  Compiled, running warmup...")

with torch.cuda.amp.autocast(dtype=torch.bfloat16):
    inp4 = torch.randint(1, len(tok), (4, 768), device=device)  # Same as training config
    try:
        out4 = model_d(input_ids=inp4, labels=inp4)
        loss4 = out4.get('loss')
        print(f"  loss={loss4.item() if loss4 is not None else None}, nan={torch.isnan(loss4).item() if loss4 is not None else 'N/A'}")
        
        # Try backward
        if loss4 is not None and not torch.isnan(loss4):
            loss4.backward()
            print("  Backward OK")
        elif loss4 is not None:
            print("  LOSS IS NAN - this is the bug!")
    except Exception as e:
        print(f"  ERROR: {e}")

# Test E: Check collator output format
print("\n=== Test E: Collator output check ===")
test_texts = ["This is a test sentence for checking the collator output format", "Another test"]
enc = tok(test_texts, max_length=64, truncation=True, padding=True, return_tensors='pt', add_special_tokens=False)
input_ids = enc['input_ids']
eos_col = torch.full((input_ids.size(0), 1), tok.eos_token_id, dtype=torch.long)
input_ids_shifted = torch.cat([input_ids[:, 1:], eos_col], dim=1)
labels = input_ids_shifted.clone()
print(f"  input_ids range: [{inputids.min().item()}, {inputids.max().item()}]")
print(f"  shifted range: [{inputids_shifted.min().item()}, {inputids_shifted.max().item()}]")
print(f"  zeros in shifted: {(inputids_shifted==0).sum().item()} / {inputids_shifted.numel()}")

# Test F: Use collator-style input with training+bf16
print("\n=== Test F: Collator-style input, train+bf16 ===")
model.train()
inp_f = inputids_shifted.to(device)
lbl_f = labels.to(device)
with torch.cuda.amp.autocast(dtype=torch.bfloat16):
    out_f = model(input_ids=inp_f, labels=lbl_f)
loss_f = out_f.get('loss')
print(f"  loss={loss_f.item() if loss_f is not None else None}, nan={torch.isnan(loss_f).item() if loss_f is not None else 'N/A'}")

print("\n=== DONE ===")
