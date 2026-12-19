#!/usr/bin/env python3
"""Test both ModelScope and HuggingFace for Qwen3.6-35B-A3B availability"""
import os, sys, json, time

print('='*60)
print(' Testing Qwen3.6-35B-A3B download sources')
print(f' Time: {time.strftime("%Y-%m-%d %H:%M:%S")}')
print('='*60)

# Test 1: Direct HF API (no mirror)
print('\n--- Test 1: HuggingFace Direct ---')
try:
    from huggingface_hub import HfApi
    api = HfApi(endpoint='https://huggingface.co')
    info = api.model_info('Qwen/Qwen3.6-35B-A3B')
    print(f'  FOUND on HF! Files: {len(info.siblings)}')
    total = sum(s.size for s in info.siblings if s.size)
    print(f'  Total size: {total/(1024**3):.2f} GB')
    for s in info.siblings[:15]:
        sz = f'{s.size/(1024**2):.0f}MB' if s.size else '?'
        print(f'    {s.rfilename:55s} {sz:>8s}')
except Exception as e:
    print(f'  ERROR: {e}')

# Test 2: ModelScope
print('\n--- Test 2: ModelScope Mirror ---')
os.environ['HF_ENDPOINT'] = 'https://www.modelscope.cn'
try:
    api2 = HfApi()
    info2 = api2.model_info('Qwen/Qwen3.6-35B-A3B')
    print(f'  FOUND on ModelScope! Files: {len(info2.siblings)}')
except Exception as e:
    print(f'  ERROR: {e}')

# Test 3: Try modelscope.cn direct search for Qwen3.6
print('\n--- Test 3: ModelScope web check ---')
import urllib.request
try:
    req = urllib.request.Request(
        'https://www.modelscope.cn/api/v1/models/Qwen/Qwen3.6-35B-A3b',
        headers={'User-Agent': 'Mozilla/5.0'}
    )
    resp = urllib.request.urlopen(req, timeout=10)
    data = json.loads(resp.read())
    print(f'  ModelScope API response: {list(data.keys())[:8]}')
    if 'Data' in data:
        d = data['Data']
        print(f'  Name: {d.get("Name","?")}')
except Exception as e:
    print(f'  ERROR: {e}')

# Test 4: Check if we can use huggingface-cli
print('\n--- Test 4: huggingface-cli download (dry run) ---')
ret = os.system('which huggingface-cli >/dev/null 2>&1')
if ret == 0:
    print('  huggingface-cli available')
else:
    print('  huggingface-cli NOT found, installing...')
    os.system('pip install -q "huggingface_hub[cli]"')

print('\n[DONE]')
