import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

print("=== FIX: Force HF CLI to use hf-mirror.com ===\n")

FLEURS_DIR = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs"
LOG_FILE = "/tmp/hf_fleurs_v5.log"

# Step 1: Kill stuck processes
print("[1] Cleaning up old processes...")
kill_cmds = [
    'kill 503218 2>/dev/null && echo "Killed old HF(503218)" || echo "503218 already dead"',
    'ps aux | grep "aria2c" | grep -v grep | awk "{print $2}" | xargs kill 2>/dev/null; echo "Killed aria2c"',
    'sleep 2',
]
for cmd in kill_cmds:
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=10)
    print("  " + stdout.read().decode().strip())

# Step 2: Check what parquet files already exist vs expected
print("\n[2] Checking parquet-data contents...")
cmd = 'ls NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs/parquet-data/all/ 2>/dev/null'
stdin, stdout, stderr = ssh.exec_command(cmd, timeout=10)
parquets = stdout.read().decode().strip()
print("  Existing: " + parquets[:300])

# Step 3: Launch with FULL mirror config (including HuggingFace Hub config)
print("\n[3] Starting HF CLI with full mirror config...")

# Key: set BOTH HF_ENDPOINT and HF_HUB_URL + use python-based download
# which properly respects these vars
full_cmd = '''export PATH="/REDACTED_HOME/.local/bin:$PATH"
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HUB_URL="https://hf-mirror.com"
export HF_MIRROR_URL="https://hf-mirror.com"
export HF_HOME="/tmp/hf_home_fleurs"
export TRANSFORMERS_OFFLINE="0"
mkdir -p $HF_HOME

cd "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs"

nohup /REDACTED_HOME/.local/bin/hf download google/fleurs \\
    --type dataset \\
    --local-dir "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs" \\
    --max-workers 6 \\
    > {LOG_FILE} 2>&1 &

echo "NEW_PID=$!"
'''.format(LOG_FILE=LOG_FILE)

stdin, stdout, stderr = ssh.exec_command(full_cmd, timeout=20)
pid_result = stdout.read().decode().strip()

if pid_result and "NEW_PID=" in pid_result:
    new_pid = pid_result.split("NEW_PID=")[1].strip()
    print("  New PID=" + new_pid)
else:
    print("  Raw: " + pid_result[:400])
    new_pid = None

# Step 4: Wait longer (tree listing takes time) then verify
print("\n[4] Waiting 30s for initialization...")
time.sleep(30)

verify = [
    ("Process", ('ps -p ' + new_pid + ' -o pid,state,%cpu,rss,etime 2>/dev/null || echo DEAD') if new_pid else ("Process", "echo NO_PID")),
    ("Net 10s", 'RX1=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); sleep 10; RX2=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); echo "$(( (RX2-RX1)/1048576 ))MB/$(( (RX2-RX1)/10485760 ))MBps"'),
    ("Log errors", 'grep -iE "(error|timeout|fail|exception|connect)" ' + LOG_FILE + ' 2>/dev/null | tail -10'),
    ("Log progress", 'tail -15 ' + LOG_FILE + ' 2>/dev/null'),
]

for title, cmd in verify:
    print("\n--- " + title + " ---")
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=25)
    out = stdout.read().decode().strip()
    if out:
        print(out)

ssh.close()

# Summary
print("\n" + "="*50)
print(f"PID={new_pid or 'UNKNOWN'}")
print(f"LOG={LOG_FILE}")
print("="*50)
