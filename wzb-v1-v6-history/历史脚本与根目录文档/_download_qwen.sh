#!/bin/bash
# Download Qwen3.6-35B-A3B in background
cd /REDACTED_HOME/minimind-o-master
export HF_HOME=~/.cache/huggingface

echo "=== Starting Qwen3.6-35B-A3B download ==="
echo "Time: $(date)"
nohup python -c "
from huggingface_hub import snapshot_download
import time, os

t0 = time.time()
print('Downloading Qwen/Qwen3.6-35B-A3B ...')
print(f'HF_HOME={os.environ.get(\"HF_HOME\", \"default\")}')
print(f'Disk free: {os.popen(\"df -h MOUNT_ROOT/新加卷/ | tail -1\").read().strip()}')

try:
    path = snapshot_download(
        repo_id='Qwen/Qwen3.6-35B-A3B',
        local_dir='/REDACTED_HOME/minimind-o-master/models/qwen3.6-35b-a3b',
        local_dir_use_symlinks=False,
    )
    elapsed = time.time() - t0
    print(f'\n[DONE] Model downloaded to: {path}')
    print(f'[DONE] Time elapsed: {elapsed:.1f}s ({elapsed/60:.1f}min)')
    
    # Verify
    size_mb = sum(os.path.join(dp, f).st_size for dp, dn, fns in os.walk(path) for f in fns if os.path.isfile(os.path.join(dp, f))) / (1024*1024)
    print(f'[DONE] Total size: {size_mb/1024:.2f} GB')
except Exception as e:
    print(f'[ERROR] {e}')
    import traceback; traceback.print_exc()
" > /REDACTED_HOME/minimind-o-master/download_qwen36.log 2>&1 &
echo "Download PID: $!"
echo "Log: /REDACTED_HOME/minimind-o-master/download_qwen36.log"
