#!/usr/bin/env python3
"""Quick test: can we connect to ModelScope and find Qwen3.6-35B-A3B?"""
import os, sys, time

os.environ['HF_ENDPOINT'] = 'https://www.modelscope.cn'

print('[1] Importing huggingface_hub...')
from huggingface_hub import snapshot_download, HfApi
print('[2] Creating API client...')
api = HfApi()
print(f'[3] Checking model: Qwen/Qwen3.6-35B-A3B')
try:
    info = api.model_info('Qwen/Qwen3.6-35B-A3B')
    print(f'[4] Model found! ID={info.id}, siblings={len(info.siblings)}')
    for s in info.siblings[:10]:
        print(f'    {s.rfilename}  ({s.size/(1024**2):.0f}MB)' if s.size else f'    {s.rfilename}')
    if len(info.siblings) > 10:
        print(f'    ... and {len(info.siblings)-10} more files')
except Exception as e:
    print(f'[ERROR] api.model_info failed: {e}')
    # Try listing
    try:
        files = api.list_repo_files('Qwen/Qwen3.6-35B-A3B', repo_type='model')
        print(f'[4b] list_repo_files: {len(files)} files')
        for f in files[:10]:
            print(f'    {f}')
    except Exception as e2:
        print(f'[ERROR] list_repo_files also failed: {e2}')

print('\n[DONE]')
