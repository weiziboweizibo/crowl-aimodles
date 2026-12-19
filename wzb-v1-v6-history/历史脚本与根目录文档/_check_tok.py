import os, json
from importlib.metadata import version

tok_path = r'c:\Users\REDACTED_USER\Desktop\WZB-MODLE\minimind-o-master\model\tokenizer.json'
print(f'Size: {os.path.getsize(tok_path)} bytes')
with open(tok_path, 'r', encoding='utf-8') as f:
    head = f.read(200)
    print(f'Head: {head[:200]}')
print(f'tokenizers: {version("tokenizers")}')

# Try loading with tokenizers directly
try:
    from tokenizers import Tokenizer
    t = Tokenizer.from_file(tok_path)
    print('TokenizerFast load: OK')
except Exception as e:
    print(f'TokenizerFast error: {e}')
