import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

print("=== FLEURS RESTART (CORRECT: --type dataset) ===\n")

FLEURS_DIR = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs"
LOG_FILE = "/tmp/hf_fleurs_v4.log"

# THE FIX: --type dataset (FLEURS is a dataset, not a model!)
print("[1] Starting HF CLI with --type dataset...")
hf_cmd = (
    'export PATH="/REDACTED_HOME/.local/bin:$PATH"; '
    'export HF_ENDPOINT="https://hf-mirror.com"; '
    'cd "' + FLEURS_DIR + '"; '
    'nohup /REDACTED_HOME/.local/bin/hf download google/fleurs '
    '--type dataset '
    '--local-dir "' + FLEURS_DIR + '" '
    '--max-workers 4 '
    '> ' + LOG_FILE + ' 2>&1 & echo "PID=$!"'
)

stdin, stdout, stderr = ssh.exec_command(hf_cmd, timeout=20)
pid_result = stdout.read().decode().strip()

if pid_result and "PID=" in pid_result:
    hf_pid = pid_result.split("PID=")[1].strip()
    print(f"  ✅ Launched PID={hf_pid}")
else:
    print(f"  Raw: {pid_result[:400]}")
    hf_pid = None

# Wait for startup (dataset download needs time to scan)
print("\n[2] Waiting 25s for initialization...")
time.sleep(25)

# Verify
print("[3] Verification:")
v1 = 'ps aux | grep "hf.*download.*fleurs" | grep -v grep || echo "NO_PROCESS"'
stdin, stdout, stderr = ssh.exec_command(v1, timeout=10)
print(f"  Process: {stdout.read().decode().strip() or '(none)'}")

if hf_pid:
    v2 = f'ps -p {hf_pid} -o pid,state,etime,%cpu,%mem,rss 2>/dev/null || echo "PID_DEAD"'
    stdin, stdout, stderr = ssh.exec_command(v2, timeout=10)
    print(f"  PIDInfo: {stdout.read().decode().strip()}")

# Network speed
v3 = 'RX1=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); sleep 5; RX2=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); MB=$(( (RX2-RX1) / 1048576 )); KB=$(( (RX2-RX1) / 1024 )); echo "NET_5s: ${MB}MB (${KB}KB)"'
stdin, stdout, stderr = ssh.exec_command(v3, timeout=15)
print(f"  Network: {stdout.read().decode().strip()}")

# Log
v4 = 'tail -30 ' + LOG_FILE + ' 2>/dev/null || echo "NO_LOG"'
stdin, stdout, stderr = ssh.exec_command(v4, timeout=10)
log_out = stdout.read().decode().strip()
if log_out:
    print(f"  Log (last 15 lines):")
    for line in log_out.split('\n')[-15:]:
        print(f"    {line}")

ssh.close()

# Final check
print("\n" + "="*50)
print(f"HF_PID={hf_pid or 'UNKNOWN'}")
print(f"LOG={LOG_FILE}")
print(f"To monitor: tail -f {LOG_FILE}")
print("="*50)
