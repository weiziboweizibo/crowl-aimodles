import sys, os, torch
sys.path.insert(0, '/REDACTED_HOME/minimind-o-master')
ckpt = torch.load('/REDACTED_HOME/minimind-o-master/checkpoints_v52_04b_textonly/interrupt_ep1_step7343.pt', map_location='cpu', weights_only=False)
print('Keys:', list(ckpt.keys()))
for k in ckpt:
    v = ckpt[k]
    if isinstance(v, dict):
        print(f'  {k}: dict({len(v)} keys)')
    else:
        print(f'  {k}: {v}')
