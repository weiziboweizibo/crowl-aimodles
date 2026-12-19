import paramiko, time

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=120):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

out, err = run(r'''
echo "=== Step 1: Install pip ==="
python3 /tmp/get-pip.py --user 2>&1 | tail -5
export PATH="$HOME/.local/bin:$PATH"
which pip3 && pip3 --version || echo "pip install FAILED"

echo ""
echo "=== Step 2: Install huggingface_hub ==="
pip3 install --user huggingface_hub[cli] 2>&1 | tail -5
export PATH="$HOME/.local/bin:$PATH"
which huggingface-cli && echo "huggingface-cli OK" || echo "FAILED"

echo ""
echo "=== Step 3: Verify HF_ENDPOINT works ==="
export HF_ENDPOINT=https://hf-mirror.com
python3 -c "
from huggingface_hub import hf_hub_url, HfApi
api = HfApi()
print('HF endpoint:', api.endpoint)
print('Connection OK')
" 2>&1 | head -5

echo ""
echo "=== Step 4: Quick test download (small file) ==="
export HF_ENDPOINT=https://hf-mirror.com
mkdir -p NAS_VOLUME/科研素材/v42_infinite_dataset/raw/.test_hf
timeout 60 python3 -c "
from huggingface_hub import snapshot_download
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
try:
    p = snapshot_download(
        repo_id='loubnabob/codeparrot',
        repo_type='dataset',
        cache_dir='/tmp/hf_cache',
        local_dir='NAS_VOLUME/科研素材/v42_infinite_dataset/raw/.test_hf/codeparrot_test',
        allow_patterns=['*.md'],
        max_workers=2,
    )
    print(f'Downloaded to: {p}')
except Exception as ex:
    print(f'Error: {ex}')
" 2>&1 | head -10
ls NAS_VOLUME/科研素材/v42_infinite_dataset/raw/.test_hf/ 2>/dev/null || echo "(empty)"

echo ""
echo "=== Step 5: Why are OSLR downloads not running? ==="
echo "Files >10MB (will be SKIPPED by adl_oslr):"
find NAS_VOLUME/科研素材/v42_infinite_dataset/raw/a_a1* -type f -size +10485760 2>/dev/null | wc -l
echo "files found"
echo ""
echo "Stalled files (has .aria2 but >30GB):"
find NAS_VOLUME/科研素材/v42_infinite_dataset/raw -name "*.aria2" 2>/dev/null | while read f; do
    target="${f%.aria2}"
    sz=$(stat -c%s "$target" 2>/dev/null || echo 0)
    if [ $sz -gt 31457280000 ]; then  # >30GB
        printf "%12d MB  STALLED?  %s\n" $((sz/1048576)) "$(basename "$target")"
    fi
done
''')
print(out)
client.close()
