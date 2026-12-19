"""Verify the new 16K tokenizer works"""
import sys
sys.path.insert(0, '/REDACTED_HOME/minimind-o-master')
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained('/REDACTED_HOME/minimind-o-master/model')
print(f"Vocab: {len(tok)}")
print(f"PAD: {tok.pad_token}({tok.pad_token_id})")
print(f"EOS: {tok.eos_token}({tok.eos_token_id})")
print(f"UNK: {tok.unk_token}({tok.unk_token_id})")

tests = [
    "Hello, world!",
    "你好世界",
    "def foo(x): return x+1",
    "The quick brown fox jumps over the lazy dog.",
]
for t in tests:
    enc = tok(t, max_length=64, truncation=True)
    dec = tok.decode(enc['input_ids'], skip_special_tokens=True)
    print(f"  [{t[:30]:<30s}] -> {len(enc['input_ids'])} tokens -> {dec[:40]}")
