import re

file_path = '/REDACTED_HOME/minimind-o-master/model/model_v52_3b.py'

with open(file_path, 'r') as f:
    content = f.read()

changes_made = 0

# 1. Add checkpoint import
if 'from torch.utils.checkpoint import checkpoint' not in content:
    content = content.replace(
        'from dataclasses import dataclass, field',
        'from torch.utils.checkpoint import checkpoint\nfrom dataclasses import dataclass, field'
    )
    changes_made += 1
    print('1. Added checkpoint import')

# 2. Fix InfiniteSiFuBlock.forward
old_sifu = '''    def forward(self, x, mask=None):
        x = self.attention(x, mask)
        x = self.ffn(x)
        return x'''

new_sifu = '''    def forward(self, x, mask=None):
        x = checkpoint(self.attention, x, mask, use_reentrant=False)
        x = checkpoint(self.ffn, x, use_reentrant=False)
        return x'''

if old_sifu in content:
    content = content.replace(old_sifu, new_sifu)
    changes_made += 1
    print('2. Fixed InfiniteSiFuBlock.forward with checkpoint')

# 3. Fix SegmentBlock layer_blocks loop
old_seg_loop = '''            for layer_block in self.layer_blocks:
                h_t_interim = layer_block(h_t_interim)'''

new_seg_loop = '''            for layer_block in self.layer_blocks:
                h_t_interim = checkpoint(layer_block, h_t_interim, use_reentrant=False)'''

if old_seg_loop in content:
    content = content.replace(old_seg_loop, new_seg_loop)
    changes_made += 1
    print('3. Fixed SegmentBlock layer_blocks with checkpoint')

# 4. Fix prelude_layers
old_prelude = '''        for layer in self.prelude_layers:
            h = layer(h)'''

new_prelude = '''        for layer in self.prelude_layers:
            h = checkpoint(layer, h, use_reentrant=False)'''

if old_prelude in content:
    content = content.replace(old_prelude, new_prelude)
    changes_made += 1
    print('4. Fixed prelude_layers with checkpoint')

# 5. Fix pass_throughs
_old_passthrough = '''                for layer in pas_block:
                    h = layer(h)'''
_new_passthrough = '''                for layer in pas_block:
                    h = checkpoint(layer, h, use_reentrant=False)'''

if _old_passthrough in content:
    content = content.replace(_old_passthrough, _new_passthrough)
    changes_made += 1
    print('5. Fixed pass_throughs with checkpoint')

# 6. Fix Final pass
old_final = '''            for layer in self.pass_throughs['Final']:
                h = layer(h)'''

new_final = '''            for layer in self.pass_throughs['Final']:
                h = checkpoint(layer, h, use_reentrant=False)'''

if old_final in content:
    content = content.replace(old_final, new_final)
    changes_made += 1
    print('6. Fixed Final pass-throughs with checkpoint')

with open(file_path, 'w') as f:
    f.write(content)

print(f'\n✅ Total changes made: {changes_made}')
print(f'File updated: {file_path}')
