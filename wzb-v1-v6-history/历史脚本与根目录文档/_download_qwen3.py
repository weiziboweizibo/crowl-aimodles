#!/usr/bin/env python3
"""Download Qwen3.6-35B-A3B from ModelScope mirror (faster in China)"""
import os, sys, time

os.chdir('/REDACTED_HOME/minimind-o-master')

print("=" * 60)
print(" Downloading Qwen3.6-35B-A3B from ModelScope")
print(f" Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
disk = os.popen("df -h MOUNT_ROOT/新加卷/ | tail -1").read().strip()
print(f" Disk: {disk}")
print("=" * 60)

# Try ModelScope first (much faster in China), fallback to HF
REPO_ID = "Qwen/Qwen3.6-35B-A3B"
LOCAL_DIR = "/REDACTED_HOME/minimind-o-master/models/qwen3.6-35b-a3b"

from huggingface_hub import snapshot_download
import traceback

t0 = time.time()

# Use ModelScope mirror endpoint
os.environ['HF_ENDPOINT'] = 'https://www.modelscope.cn'

print(f"\n[INFO] Using ModelScope mirror: {os.environ['HF_ENDPOINT']}")
print(f"[INFO] Repo: {REPO_ID}")
print(f"[INFO] Target: {LOCAL_DIR}")

try:
    path = snapshot_download(
        repo_id=REPO_ID,
        local_dir=LOCAL_DIR,
    )
    
    elapsed = time.time() - t0
    
    # Stats
    total_size = 0
    file_count = 0
    for dp, dn, fns in os.walk(path):
        for f in fns:
            fp = os.path.join(dp, f)
            if os.path.isfile(fp):
                total_size += os.path.getsize(fp)
                file_count += 1
    
    print(f"\n{'='*60}")
    print(f" DOWNLOAD COMPLETE!")
    print(f"{'='*60}")
    print(f"  Path:     {path}")
    print(f"  Files:    {file_count}")
    print(f"  Size:     {total_size / (1024**3):.2f} GB")
    print(f"  Time:     {elapsed:.1f}s ({elapsed/60:.1f}min)")
    
except Exception as e:
    print(f"\n[ERROR] ModelScope failed: {e}")
    print("[FALLBACK] Trying HuggingFace directly...")
    
    # Remove env var to use default HF
    del os.environ['HF_ENDPOINT']
    
    try:
        path = snapshot_download(
            repo_id=REPO_ID,
            local_dir=LOCAL_DIR,
        )
        
        elapsed = time.time() - t0
        
        total_size = 0
        file_count = 0
        for dp, dn, fns in os.walk(path):
            for f in fns:
                fp = os.path.join(dp, f)
                if os.path.isfile(fp):
                    total_size += os.path.getsize(fp)
                    file_count += 1
        
        print(f"\n{'='*60}")
        print(f" DOWNLOAD COMPLETE (via HuggingFace)!")
        print(f"{'='*60}")
        print(f"  Path:     {path}")
        print(f"  Files:    {file_count}")
        print(f"  Size:     {total_size / (1024**3):.2f} GB")
        print(f"  Time:     {elapsed:.1f}s ({elapsed/60:.1f}min)")
        
    except Exception as e2:
        print(f"\n[FATAL] Both mirrors failed:")
        print(f"  ModelScope: {e}")
        print(f"  HuggingFace: {e2}")
        traceback.print_exc()
        sys.exit(1)

# List key files
if os.path.exists(LOCAL_DIR):
    print(f"\n  Key files:")
    for f in sorted(os.listdir(LOCAL_DIR))[:25]:
        fp = os.path.join(LOCAL_DIR, f)
        if os.path.isfile(fp):
            sz = os.path.getsize(fp) / (1024**2)
            print(f"    {f:45s} {sz:8.1f} MB")
        else:
            print(f"    {f:45s} [DIR]")
