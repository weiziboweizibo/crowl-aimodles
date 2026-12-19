#!/usr/bin/env python3
"""Download Qwen2.5-7B-Instruct GGUF model (Q4_K_M, ~4.5GB)"""
import os, sys, time, urllib.request, ssl

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct-GGUF"
GGUF_FILE = "qwen2.5-7b-instruct-q4_k_m.gguf"
LOCAL_DIR = "/REDACTED_HOME/minimind-o-master/models/qwen2.5-7b-gguf"
LOCAL_PATH = os.path.join(LOCAL_DIR, GGUF_FILE)

os.makedirs(LOCAL_DIR, exist_ok=True)

print("=" * 60)
print(f" Downloading {GGUF_FILE}")
print(f" Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
disk = os.popen("df -h MOUNT_ROOT/新加卷/ | tail -1").read().strip()
print(f" Disk: {disk}")
print("=" * 60)

# Try multiple download sources
sources = [
    # ModelScope mirror
    ("ModelScope",
     f"https://www.modelscope.cn/models/{MODEL_NAME}/resolve/master/{GGUF_FILE}"),
    # HuggingFace direct
    ("HuggingFace",
     f"https://huggingface.co/{MODEL_NAME}/resolve/main/{GGUF_FILE}"),
    # HF mirror sites
    ("HF Mirror 1",
     f"https://hf-mirror.com/{MODEL_NAME}/resolve/main/{GGUF_FILE}"),
]

ctx = ssl.create_default_context()

for name, url in sources:
    if os.path.exists(LOCAL_PATH) and os.path.getsize(LOCAL_PATH) > 100000000:
        print(f"\n[SKIP] File already exists: {LOCAL_PATH} ({os.path.getsize(LOCAL_PATH)/(1024**3):.2f} GB)")
        sys.exit(0)

    print(f"\n[{name}] Trying: {url}")
    try:
        req = urllib.request.Request(url, headers={
            'User-Agent': 'Mozilla/5.0 (wget)',
        })
        t0 = time.time()
        resp = urllib.request.urlopen(req, timeout=30, context=ctx)
        total = int(resp.headers.get('Content-Length', 0))
        print(f"  Connected! Size: {total/(1024**3):.2f} GB")

        downloaded = 0
        with open(LOCAL_PATH, 'wb') as f:
            while True:
                chunk = resp.read(1024*1024)  # 1MB chunks
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if total > 0 and downloaded % (10*1024*1024) < 1024*1024:
                    pct = downloaded / total * 100
                    speed = downloaded / (time.time() - t0) / (1024*1024)
                    eta = (total - downloaded) / (downloaded / (time.time() - t0)) if downloaded > 0 else 0
                    print(f"  {pct:.1f}% ({downloaded/(1024**3):.2f}/{total/(1024**3):.2f} GB) | {speed:.1f} MB/s | ETA: {eta/60:.0f}min", end='\r')

        elapsed = time.time() - t0
        size_mb = os.path.getsize(LOCAL_PATH) / (1024*1024)
        print(f"\n{'='*60}")
        print(f" DOWNLOAD COMPLETE via {name}!")
        print(f"  Path: {LOCAL_PATH}")
        print(f"  Size: {size_mb:.1f} MB ({os.path.getsize(LOCAL_PATH)/(1024**3):.2f} GB)")
        print(f"  Time: {elapsed:.1f}s ({elapsed/60:.1f}min)")
        print(f"  Speed: {size_mb/elapsed:.1f} MB/s")
        print(f"{'='*60}")
        sys.exit(0)

    except Exception as e:
        print(f"  FAILED: {e}")
        if os.path.exists(LOCAL_PATH):
            os.remove(LOCAL_PATH)
        continue

print("\n[ERROR] All sources failed!")
sys.exit(1)
