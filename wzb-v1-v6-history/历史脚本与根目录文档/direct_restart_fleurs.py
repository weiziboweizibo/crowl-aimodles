import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

print("=== Direct FLEURS Restart ===\n")

FLEURS_DIR = "NAS_VOLUME/keji_sucai/v42_infinite_dataset/raw/d_dialects/fleurs"
LOG_DIR = "NAS_VOLUME/keji_sucai/v42_infinite_dataset/nas_download_scripts/logs"

# Step 1: Check current state
print("[1] Current state...")
cmds = f"""
echo "--- FLEURS size ---"
du -sh {FLEURS_DIR} 2>/dev/null
echo "--- Incomplete files ---"
find {FLEURS_DIR}/.cache -name '*.incomplete' 2>/dev/null | wc -l
echo "--- Languages ---"
ls -d {FLEURS_DIR}DATA_ROOT/*/ 2>/dev/null | wc -l
"""
stdin, stdout, stderr = ssh.exec_command(cmds, timeout=20)
print(stdout.read().decode())

# Step 2: Launch HF CLI directly with nohup and correct paths
print("\n[2] Starting HF CLI directly (nohup + resume)...")

# Use the full path to hf and explicit log path
hf_cmd = f"""
export PATH="/REDACTED_HOME/.local/bin:$PATH"
export HF_ENDPOINT="https://hf-mirror.com"
mkdir -p {LOG_DIR}
cd {FLEURS_DIR}
nohup /REDACTED_HOME/.local/bin/hf download google/fleurs \\
    --local-dir "{FLEURS_DIR}" \\
    --resume \\
    --max-workers 4 \\
    > {LOG_DIR}/hf_fleurs_direct.log 2>&1 &
echo "HF_PID=$!"
"""

stdin, stdout, stderr = ssh.exec_command(hf_cmd, timeout=30)
result = stdout.read().decode().strip()
print(f"  Result: {result}")

# Extract PID
hf_pid = None
for line in result.split('\n'):
    if 'HF_PID=' in line:
        hf_pid = line.split('=')[1].strip()
        break

if hf_pid:
    print(f"  ✅ HF CLI launched, PID={hf_pid}")
else:
    print(f"  ⚠️ Could not extract PID from: {result}")

# Step 3: Wait and verify
print("\n[3] Waiting 10s then verifying...")
time.sleep(10)

verify = f"""
echo "--- Process check ---"
ps aux | grep 'hf download.*fleurs' | grep -v grep || echo 'NO HF PROCESS'
echo "--- PID {hf_pid or '?'} check ---"""
if hf_pid:
    verify += f"""ps -p {hf_pid} -o pid,state,etime,%cpu,%mem 2>/dev/null || echo 'PID not found'
"""
verify += f"""
echo "--- Network speed test (5s) ---"
RX1=$(cat /proc/net/dev | grep eth0 | awk '{{print $2}}')
sleep 5
RX2=$(cat /proc/net/dev | grep eth0 | awk '{{print $2}}')
echo "Bytes in 5s: $((RX2-RX1)) (~$(((RX2-RX1)/5/1024)) KB/s)"
echo "--- Log tail ---"
tail -10 {LOG_DIR}/hf_fleurs_direct.log 2>/dev/null || echo 'No log yet'
"""

stdin, stdout, stderr = ssh.exec_command(verify, timeout=30)
print(stdout.read().decode())

ssh.close()
print("\n=== Done ===")
