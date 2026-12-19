#!/usr/bin/env python3
"""Download Qwen3.6-35B-A3B using ModelScope SDK"""
import os, sys, time

os.chdir('/REDACTED_HOME/minimind-o-master')

print("=" * 60)
print(" Downloading Qwen3.6-35B-A3B via ModelScope SDK")
print(f" Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
disk = os.popen("df -h MOUNT_ROOT/新加卷/ | tail -1").read().strip()
print(f" Disk: {disk}")
print("=" * 60)

t0 = time.time()

try:
    from modelscope import snapshot_download
    print("\n[1] ModelScope SDK imported OK")
    print("[2] Starting snapshot_download...")

    path = snapshot_download(
        'Qwen/Qwen3.6-35B-A3b',
        cache_dir='/REDACTED_HOME/minimind-o-master/models',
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

except ImportError as e:
    print(f"[ERROR] modelscope not installed: {e}")
    print("Installing...")
    os.system('pip install modelscope')
    print("Please re-run this script after installation.")
except Exception as e:
    print(f"\n[ERROR] {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
