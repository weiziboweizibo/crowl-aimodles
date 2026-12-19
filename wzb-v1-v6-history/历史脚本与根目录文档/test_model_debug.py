import torch
import sys
sys.path.insert(0, "/REDACTED_HOME/minimind-o-master")
from model.model_v52_04b_textonly import BriCTMTextOnly04BConfig, MiniMindCTMBriLLM_TextOnly_04B

config = BriCTMTextOnly04BConfig()
model = MiniMindCTMBriLLM_TextOnly_04B(config).cuda()
model.train()

print("Testing ALL layers after .mT fix...")
B, S = 1, 32
input_ids = torch.randint(0, config.vocab_size, (B, S)).cuda()

hidden = model.word_embeddings(input_ids.clamp(0, config.vocab_size - 1))
position_ids = torch.arange(S, device=hidden.device).unsqueeze(0).expand(B, -1)

for idx, layer in enumerate(model.layers):
    try:
        hidden, aux_loss = layer(hidden, position_ids=position_ids)
        print(f"Layer {idx}: ✅ output={hidden.shape}")
    except Exception as e:
        print(f"Layer {idx}: ❌ ERROR - {e}")
        break
else:
    print(f"\n✅ All {len(model.layers)} layers passed!")

# Also test full forward
print("\nTesting full model forward...")
input_ids2 = torch.randint(0, config.vocab_size, (B, S)).cuda()
labels = input_ids2.clone()
try:
    result = model(input_ids2, labels)
    print(f"✅ Full forward OK! loss={result['loss'].item():.4f}")
except Exception as e:
    print(f"❌ Full forward failed: {e}")
