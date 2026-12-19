import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

print("=== FLEURS Restart (CORRECT PATH) ===\n")

# CORRECT path with Chinese characters
FLEURS_DIR = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs"
LOG_FILE = "/tmp/hf_fleurs_restart.log"

# Step 1: Verify the correct path works
print("[1] Verifying correct path...")
cmd = f'ls -la "{FLEURS_DIR}" 2>/dev/null && echo "PATH_OK" || echo "PATH_FAIL"'
stdin, stdout, stderr = ssh.exec_command(cmd, timeout=10)
result = stdout.read().decode().strip()
print(f"  {result}")

# Step 2: Check current state with correct path
print("\n[2] Current FLEURS state...")
cmds = f"""
echo "--- Size ---"
du -sh {FLEURS_DIR} 2>/dev/null
echo "--- Languages ---"
ls -d {FLEURS_DIR}DATA_ROOT/*/ 2>/dev/null | wc -l
echo "--- Incomplete ---"
find {FLEURS_DIR}/.cache -name '*.incomplete' 2>/dev/null | wc -l
find {FLEURS_DIR}/.cache -name '*.incomplete' 2>/dev/null
"""
stdin, stdout, stderr = ssh.exec_command(cmds, timeout=20)
print(stdout.read().decode())

# Step 3: Launch HF CLI with CORRECT path
print("\n[3] Starting HF CLI download with --resume...")

# Build command as single string to avoid path expansion issues
hf_launch = f'''export PATH="/REDACTED_HOME/.local/bin:$PATH"
export HF_ENDPOINT="https://hf-mirror.com"
cd "{FLEURS_DIR}"
nohup /REDACTED_HOME/.local/bin/hf download google/fleurs \\
    --local-dir "{FLEURS_DIR}" \\
    --resume \\
    --max-workers 4 \\
    > {LOG_FILE} 2>&1 &
echo $!
'''

stdin, stdout, stderr = ssh.exec_command(hf_launch, timeout=20)
pid_result = stdout.read().decode().strip()
err_result = stderr.read().decode().strip()

if pid_result:
    hf_pid = pid_result.strip()
    print(f"  ✅ HF CLI launched! PID={hf_pid}")
else:
    print(f"  ⚠️ No PID returned")
    print(f"  stdout: [{pid_result[:200]}]")
    print(f"  stderr: [{err_result[:200]}]")
    hf_pid = None

# Step 4: Wait and verify
print("\n[4] Waiting 15s for startup...")
time.sleep(15)

verify_cmd = f"""
echo "=== Process Check ==="
ps aux | grep 'hf.*download.*fleurs' | grep -v grep || echo "NO HF PROCESS RUNNING"
"""
if hf_pid:
    verify_cmd += f"""
echo "=== PID {hf_pid} Details ==="
ps -p {hf_pid} -o pid,state,etime,%cpu,%mem,rss 2>/dev/null || echo "PID {hf_pid} NOT FOUND"
"""

verify_cmd += f"""
echo "=== Network Activity ==="
RX1=$(cat /proc/net/dev | grep eth0 | awk '{{print $2}}')
sleep 5
RX2=$(cat /proc/net/dev | grep eth0 | awk '{{print $2}}')
DIFF=$((RX2-RX1))
echo "RX in 5s: $DIFF bytes (~$((DIFF/5/1024)) KB/s, ~$((DIFF/5/1048576)) MB/s)"

echo "=== Log Output (last 20 lines) ==="
tail -20 {LOG_FILE} 2>/dev/null || echo "(no log yet)"
"""

stdin, stdout, stderr = ssh.exec_command(verify_cmd, timeout=30)
print(stdout.read().decode())

ssh.close()
print("\n=== Done ===")
