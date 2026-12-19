import sys
sys.path.insert(0, '/REDACTED_HOME/minimind-o-master')

from dataset.cached_omni_dataset import CachedOmniDataset
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained('./model')
ds = CachedOmniDataset('./dataset/sft_a2a.parquet', tok, './dataset/audio_cache', 350)
item = ds[0]

print('=== Dataset Item Format ===')
print('Type:', type(item))
print('Length:', len(item) if hasattr(item, '__len__') else 'N/A')

if isinstance(item, (tuple, list)):
    print('Format: TUPLE/LIST')
    for i, v in enumerate(item):
        shape_str = str(v.shape) if hasattr(v, 'shape') else 'N/A'
        print(f'  [{i}] {type(v).__name__}: {shape_str}')
elif isinstance(item, dict):
    print('Format: DICT')
    for k, v in item.items():
        shape_str = str(v.shape) if hasattr(v, 'shape') else 'N/A'
        print(f'  [{k}] {type(v).__name__}: {shape_str}')
