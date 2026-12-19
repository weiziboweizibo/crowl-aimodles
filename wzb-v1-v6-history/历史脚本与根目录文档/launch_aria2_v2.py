import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

print("=== ARIA2C Acceleration v2 ===\n")

FLEURS_DIR = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs"
ARIA2C = "NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c"
ARIA_LIB = "NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib"
INC_FILE = FLEURS_DIR + '/.cache/huggingface/download/parquet-data/all/F4xaDu6I1XUUPtkvpLKt5XX5Fs8=.d868edc0e75d3f55c67da62a9044e37699993ed09a6842e81571651ac87d7781.incomplete'
REL_PATH = "parquet-data/all/F4xaDu6I1XUUPtkvpLKt5XX5Fs8=.d868edc0e75d3f55c67da62a9044e37699993ed09a6842e81571651ac87d7781"
URL = "https://hf-mirror.com/datasets/google/fleurs/resolve/main/" + REL_PATH

# Step 1: Test URL
print("[1] Testing URL...")
cmd = 'curl -sI --connect-timeout 5 --max-time 10 "' + URL + '" 2>/dev/null | head -3'
stdin, stdout, stderr = ssh.exec_command(cmd, timeout=20)
print(stdout.read().decode().strip()[:200])

# Step 2: Launch aria2c
print("\n[2] Starting aria2c (continue mode)...")
aria2_cmd = (
    'export LD_LIBRARY_PATH="' + ARIA_LIB + ':$LD_LIBRARY_PATH"\n'
    'nohup ' + ARIA2C + '\n'
    '    -x 16 -s 16 -j 8 -k 4M\n'
    '    --max-concurrent-downloads=8\n'
    '    --split=16 --min-split-size=2M\n'
    '    -c --allow-overwrite=true\n'
    '    --check-certificate=false\n'
    '    --auto-file-renaming=false\n'
    '    --file-allocation=falloc\n'
    '    --summary-interval=5\n'
    '    --console-log-level=notice\n'
    '    -o "' + REL_PATH + '"\n'
    '    "' + URL + '"\n'
    '    > /tmp/aria2_fleurs_v2.out 2>&1 &\n'
    'echo "ARIA_PID=$!"'
)

stdin, stdout, stderr = ssh.exec_command(aria2_cmd, timeout=20)
pid_result = stdout.read().decode().strip()
err_result = stderr.read().decode().strip()

if pid_result and "ARIA_PID=" in pid_result:
    aria_pid = pid_result.split("ARIA_PID=")[1].strip()
    print("  Launched PID=" + aria_pid)
else:
    print("  stdout: " + pid_result[:300])
    if err_result:
        print("  stderr: " + err_result[:200])
    aria_pid = None

# Step 3: Verify
print("\n[3] Waiting 12s...")
time.sleep(12)

checks = [
    ("aria2c", ('ps -p ' + aria_pid + ' -o pid,state,%cpu,rss,etime 2>/dev/null || echo DEAD') if aria_pid else ("aria2c", "echo NO_PID")),
    ("HF CLI", "ps -p 503218 -o pid,%cpu,rss,etime 2>/dev/null || echo HF_DEAD"),
    ("Net 5s", 'RX1=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); sleep 5; RX2=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); echo "$(( (RX2-RX1)/1048576 ))MB/$(( (RX2-RX1)/10485760 ))MBps"'),
    ("aria2 log", "tail -25 /tmp/aria2_fleurs_v2.out 2>/dev/null"),
]

for title, cmd in checks:
    print("\n--- " + title + " ---")
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=20)
    out = stdout.read().decode().strip()
    if out:
        print(out)
    else:
        print("  (empty)")

ssh.close()
print("\n=== Done ===")
