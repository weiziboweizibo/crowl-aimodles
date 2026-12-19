import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

print("=== FLEURS Restart (FIXED v3) ===\n")

FLEURS_DIR = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs"
LOG_FILE = "/tmp/hf_fleurs_v3.log"

# Step 1: Launch WITHOUT --resume
print("[1] Starting HF CLI download...")
hf_cmd = 'export PATH="/REDACTED_HOME/.local/bin:$PATH"; export HF_ENDPOINT="https://hf-mirror.com"; cd "' + FLEURS_DIR + '"; nohup /REDACTED_HOME/.local/bin/hf download google/fleurs --local-dir "' + FLEURS_DIR + '" --max-workers 4 > ' + LOG_FILE + ' 2>&1 & echo "PID=$!"'

stdin, stdout, stderr = ssh.exec_command(hf_cmd, timeout=20)
pid_result = stdout.read().decode().strip()

if pid_result and "PID=" in pid_result:
    hf_pid = pid_result.split("PID=")[1].strip()
    print(f"  Launched! PID={hf_pid}")
else:
    print(f"  Raw: {pid_result[:300]}")
    hf_pid = None

# Step 2: Wait
print("[2] Waiting 20s...")
time.sleep(20)

# Step 3: Verify with separate commands
print("[3] Verification:")

check_cmds = [
    'ps aux | grep "hf.*download.*fleurs" | grep -v grep || echo "NOT_RUNNING"',
]
if hf_pid:
    check_cmds.append(f'ps -p {hf_pid} -o pid,state,etime,%cpu,%mem,rss 2>/dev/null || echo "DEAD"')
check_cmds.append('RX1=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); sleep 5; RX2=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); echo "NET_5s:$((RX2-RX1))bytes"')
check_cmds.append('tail -25 ' + LOG_FILE + ' 2>/dev/null || echo "NO_LOG"')

for cmd in check_cmds:
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=15)
    out = stdout.read().decode().strip()
    print(f"  {out}")

ssh.close()
print("\n=== Done ===")
