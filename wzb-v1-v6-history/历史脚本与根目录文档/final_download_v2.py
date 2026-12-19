import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

print("=== Fixed Python Download ===\n")

PY = "/usr/bin/python3"
LOG = "/tmp/hf_fleurs_final.log"

# Fixed script - no 'retries' arg
script = '''import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from huggingface_hub import snapshot_download

log_f = open("''' + LOG + '''", "a")
def log(msg):
    log_f.write(msg + "\\n")
    log_f.flush()
    print(msg)

log("START snapshot_download google/fleurs v2")

try:
    r = snapshot_download(
        repo_id="google/fleurs",
        repo_type="dataset",
        local_dir="NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs",
        max_workers=6,
        etag_timeout=30,
    )
    log(f"DONE: {r}")
except Exception as e:
    log(f"FAIL: {type(e).__name__}: {e}")
finally:
    log_f.close()
'''

import base64
encoded = base64.b64encode(script.encode()).decode()
cmd = 'echo ' + encoded + ' | base64 -d > /tmp/dl_f.py && echo OK'
stdin, stdout, stderr = ssh.exec_command(cmd, timeout=10)
print("[1] Script written: " + stdout.read().decode().strip())

# Run
run_cmd = (
    'export HF_ENDPOINT="https://hf-mirror.com"\n'
    'export HF_HUB_URL="https://hf-mirror.com"\n'
    'cd NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs\n'
    'nohup ' + PY + ' /tmp/dl_f.py > /tmp/hf_fleurs_final.out 2>&1 &\n'
    'echo PID=$!\n'
)

stdin, stdout, stderr = ssh.exec_command(run_cmd, timeout=20)
pid_result = stdout.read().decode().strip()

if pid_result and "PID=" in pid_result:
    py_pid = pid_result.split("PID=")[1].strip()
    print("\n[2] Launched PID=" + py_pid)
else:
    print("\n[2] Raw: " + pid_result[:400])
    py_pid = None

# Wait longer this time
print("\n[3] Waiting 30s...")
time.sleep(30)

checks = [
    ("Process", ('ps -p ' + py_pid + ' -o pid,state,%cpu,rss,etime 2>/dev/null || echo DEAD') if py_pid else ("Process", "echo NO_PID")),
    ("Net 10s", 'RX1=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); sleep 10; RX2=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); echo "$(( (RX2-RX1)/1048576 ))MB/$(( (RX2-RX1)/10485760 ))MBps"'),
    ("Log", 'tail -25 ' + LOG + ' 2>/dev/null'),
]

for title, cmd in checks:
    print("\n--- " + title + " ---")
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=25)
    out = stdout.read().decode().strip()
    if out:
        print(out)

ssh.close()
