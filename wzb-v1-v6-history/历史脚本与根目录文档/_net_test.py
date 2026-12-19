#!/usr/bin/env python3
"""Network diagnostic + download strategy test"""
import os, sys, json, urllib.request, ssl, time

print('='*60)
print(' Network Diagnostic for Model Download')
print(f' Time: {time.strftime("%Y-%m-%d %H:%M:%S")}')
print('='*60)

# 1. Basic connectivity
tests = [
    ('HuggingFace', 'https://huggingface.co'),
    ('ModelScope',  'https://www.modelscope.cn'),
    ('HF CDN',      'https://cdn-lfs.huggingface.co'),
]

ctx = ssl.create_default_context()
for name, url in tests:
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        t0 = time.time()
        resp = urllib.request.urlopen(req, timeout=15, context=ctx)
        elapsed = time.time() - t0
        print(f'  [OK] {name:12s} {url:40s} -> {resp.status} ({elapsed:.1f}s)')
    except Exception as e:
        print(f'  [FAIL] {name:12s} {url:40s} -> {e}')

# 2. Check if model exists via raw HTTP (not HF API)
print('\n--- Direct URL tests ---')
# Try to access the model page or files directly
hf_urls = [
    f'https://huggingface.co/Qwen/Qwen3.6-35B-A3B/resolve/main/config.json',
    f'https://huggingface.co/Qwen/Qwen3.6-35B-A3B/raw/main/config.json',
]
for url in hf_urls:
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        t0 = time.time()
        resp = urllib.request.urlopen(req, timeout=15, context=ctx)
        data = json.loads(resp.read())
        elapsed = time.time() - t0
        print(f'  [OK] {url}')
        print(f'       Config: model_type={data.get("model_type","?")}, vocab_size={data.get("vocab_size","?")} ({elapsed:.1f}s)')
        break
    except Exception as e:
        print(f'  [FAIL] {url} -> {e}')

# 3. Check huggingface-cli
print('\n--- huggingface-cli ---')
ret = os.system('which huggingface-cli >/dev/null 2>&1')
if ret == 0:
    print('  huggingface-cli: available')
    # Test with --include-pattern (dry run-ish)
    ret2 = os.system('timeout 15 huggingface-cli download Qwen/Qwen3.6-35B-A3B --include "*.json" --dry-run 2>&1 | head -5')
else:
    print('  huggingface-cli: NOT found')

# 4. Disk space
print('\n--- Disk ---')
os.system("df -h /REDACTED_HOME/minimind-o-master/models/ 2>/dev/null || df -h / | tail -1")

# 5. Strategy recommendation
print('\n' + '='*60)
print(' STRATEGY RECOMMENDATION')
print('='*60)

print('''
If HuggingFace is blocked/timing out but ModelScope web works:
Option A: Use git clone from ModelScope
  git clone https://www.modelscope.cn/Qwen/Qwen3.6-35B-A3b.git

Option B: Download individual files via wget/curl from HF mirrors
Option C: Use a proxy/VPN for HF access

Option D: Use smaller teacher model that's already cached
''')

print('[DONE]')
