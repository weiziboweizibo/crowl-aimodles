import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

print("=== Bypass API: Direct Download Strategy ===\n")

# Step 1: Kill stuck Python process
print("[1] Killing stuck process...")
stdin, stdout, stderr = ssh.exec_command('kill 512953 2>/dev/null && echo KILLED || echo DEAD', timeout=5)
print("  " + stdout.read().decode().strip())
time.sleep(2)

# Step 2: Get the actual file list from hf-mirror.com (bypassing huggingface.co)
# We can get it from the dataset card or by trying the resolve API on hf-mirror.com
print("\n[2] Getting file list from hf-mirror.com...")

# Try hf-mirror's own API for datasets
get_files_cmd = r'''export HF_ENDPOINT="https://hf-mirror.com"
# Method 1: Try hf-mirror's dataset info API
curl -s --connect-timeout 10 "https://hf-mirror.com/api/datasets/google/fleurs" 2>/dev/null | python3 -c "
import sys,json
try:
    d=json.load(sys.stdin)
    siblings=d.get('siblings',[])
    print(f'Total files in metadata: {len(siblings)}')
    for s in siblings[:30]:
        print(f'  {s.get(\"rfilename\",\"?\")}')
except Exception as e:
    print(f'Parse error: {e}')
" 2>/dev/null || echo "METHOD1_FAILED"

# Method 2: Try the tree/resolve API on mirror
echo "---"
curl -s --connect-timeout 10 "https://hf-mirror.com/datasets/google/fleurs/tree/main" 2>/dev/null | head -50 || echo "METHOD2_FAILED"
'''

stdin, stdout, stderr = ssh.exec_command(get_files_cmd, timeout=30)
files_result = stdout.read().decode()
print(files_result[:1500])

# Step 3: Alternative - use git-lfs style clone from mirror
print("\n[3] Trying git-lfs clone approach...")
git_cmd = r'''
cd NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs

# Check if .git exists (from previous partial download)
ls -la .git 2>/dev/null && echo "GIT_EXISTS" || echo "NO_GIT"

# Check git lfs availability
which git-lfs 2>/dev/null && echo "LFS_OK" || echo "NO_LFS"

# Count what we have vs need
echo "Audio dirs:"; ls data/*/ 2>/dev/null | wc -l
echo "Parquet files:"; ls parquet-data/all/*.parquet 2>/dev/null | wc -l
'''
stdin, stdout, stderr = ssh.exec_command(git_cmd, timeout=15)
print(stdout.read().decode())

# Step 4: Final strategy - use HF_CLI with HF_HOME pointing to a config that forces all through mirror
print("\n[4] Final attempt: HF CLI + full proxy config...")
final_cmd = r'''export PATH="/REDACTED_HOME/.local/bin:$PATH"
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HUB_URL="https://hf-mirror.com"  
export HOME="/tmp/hf_fleurs_home"
mkdir -p $HOME/.cache/huggingface

# Create huggingface config to force all traffic through mirror
cat > $HOME/.cache/huggingface/config.json << 'EOF'
{
  "HF_MIRROR_URL": "https://hf-mirror.com",
  "HF_ENDPOINT": "https://hf-mirror.com",
  "endpoint": "https://hf-mirror.com"
}
EOF

echo "Config written:"
cat $HOME/.cache/huggingface/config.json

cd "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs"

nohup /REDACTED_HOME/.local/bin/hf download google/fleurs \
    --type dataset \
    --local-dir "." \
    --max-workers 6 \
    > /tmp/hf_final_v3.log 2>&1 &

echo "PID=$!"
'''

stdin, stdout, stderr = ssh.exec_command(final_cmd, timeout=20)
pid_out = stdout.read().decode().strip()
if pid_out and "PID=" in pid_out:
    final_pid = pid_out.split("PID=")[1].strip()
    print("  Launched PID=" + final_pid)
else:
    print("  Raw: " + pid_out[:400])
    final_pid = None

# Wait and verify
print("\n[5] Waiting 25s...")
time.sleep(25)

v_cmds = [
    ("Process", ('ps -p ' + final_pid + ' -o pid,state,%cpu,rss,etime 2>/dev/null || echo DEAD') if final_pid else ("Process", "echo NO_PID")),
    ("Net 8s", 'RX1=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); sleep 8; RX2=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); echo "$(( (RX2-RX1)/1048576 ))MB/$(( (RX2-RX1)/10485760 ))MBps"'),
    ("Log", 'tail -20 /tmp/hf_final_v3.log 2>/dev/null'),
]

for title, cmd in v_cmds:
    print("\n--- " + title + " ---")
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=20)
    print(stdout.read().decode().strip() or "(empty)")

ssh.close()
