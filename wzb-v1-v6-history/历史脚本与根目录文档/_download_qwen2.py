#!/usr/bin/env python3
"""Download Qwen3.6-35B-A3B with detailed progress"""
import os, sys, time

os.chdir('/REDACTED_HOME/minimind-o-master')
os.environ['HF_HOME'] = os.path.expanduser('~/.cache/huggingface')

print("=" * 60)
print(" Downloading Qwen/Qwen3.6-35B-A3B")
print(f" HF_HOME: {os.environ['HF_HOME']}")
print(f" Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
disk = os.popen("df -h MOUNT_ROOT/新加卷/ | tail -1").read().strip()
print(f" Disk: {disk}")
print("=" * 60)

from huggingface_hub import snapshot_download
import traceback

try:
    t0 = time.time()
    repo_id = "Qwen/Qwen3.6-35B-A3B"
    local_dir = "/REDACTED_HOME/minimind-o-master/models/qwen3.6-35b-a3b"
    
    print(f"\n[1/2] Snapshot download: {repo_id}")
    print(f"      Target: {local_dir}")
    
    path = snapshot_download(
        repo_id=repo_id,
        local_dir=local_dir,
        local_dir_use_symlinks=False,
        resume_download=True,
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
    print(f" DOWNLOAD COMPLETE")
    print(f"{'='*60}")
    print(f"  Path:     {path}")
    print(f"  Files:    {file_count}")
    print(f"  Size:     {total_size / (1024**3):.2f} GB")
    print(f"  Time:     {elapsed:.1f}s ({elapsed/60:.1f}min)")
    
    # List key files
    print(f"\n  Key files:")
    for f in sorted(os.listdir(path))[:20]:
        fp = os.path.join(path, f)
        if os.path.isfile(fp):
            sz = os.path.getsize(fp) / (1024**2)
            print(f"    {f:40s} {sz:8.1f} MB")
        else:
            print(f"    {f:40s} [DIR]")
            
except Exception as e:
    print(f"\n[FATAL ERROR] {e}")
    traceback.print_exc()
    sys.exit(1)
