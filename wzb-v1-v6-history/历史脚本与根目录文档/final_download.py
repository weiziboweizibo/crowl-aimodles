import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

print("=== Final Fix: System Python Download ===\n")

PY = "/usr/bin/python3"
LOG = "/tmp/hf_fleurs_final.log"

# Step 1: Install huggingface_hub if needed + check version
print("[1] Checking/Installing huggingface_hub...")
cmd = PY + ' -c "from huggingface_hub import __version__; print(__version__)" 2>/dev/null || echo NEED_INSTALL'
stdin, stdout, stderr = ssh.exec_command(cmd, timeout=10)
ver = stdout.read().decode().strip()
print("  Version: " + ver)

if "NEED_INSTALL" in ver:
    print("  Installing...")
    cmd = 'pip3 install --break-system-packages huggingface_hub>=0.25.0 2>&1 | tail -5'
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=120)
    print("  " + stdout.read().decode()[-300:])

# Step 2: Write download script
print("\n[2] Writing download script...")

script = '''import os, sys
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from huggingface_hub import snapshot_download

log_f = open("''' + LOG + '''", "a")
def log(msg):
    log_f.write(msg + "\\n")
    log_f.flush()
    print(msg)

log("START snapshot_download google/fleurs (dataset)")

try:
    r = snapshot_download(
        repo_id="google/fleurs",
        repo_type="dataset",
        local_dir="NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs",
        local_dir_use_symlinks=False,
        max_workers=6,
        resume_download=True,
        etag_timeout=30,
        retries=5,
    )
    log(f"DONE: {r}")
except Exception as e:
    log(f"FAIL: {e}")
finally:
    log_f.close()
'''

import base64
encoded = base64.b64encode(script.encode()).decode()
cmd = 'echo ' + encoded + ' | base64 -d > /tmp/dl_f.py && echo OK'
stdin, stdout, stderr = ssh.exec_command(cmd, timeout=10)
print("  " + stdout.read().decode().strip())

# Step 3: Run
print("\n[3] Launching...")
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
    print("  PID=" + py_pid)
else:
    print("  Raw: " + pid_result[:400])
    py_pid = None

# Step 4: Wait 25s then verify
print("\n[4] Waiting 25s for startup...")
time.sleep(25)

checks = [
    ("Process", ('ps -p ' + py_pid + ' -o pid,state,%cpu,rss,etime 2>/dev/null || echo DEAD') if py_pid else ("Process", "echo NO_PID")),
    ("Net 8s", 'RX1=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); sleep 8; RX2=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); echo "$(( (RX2-RX1)/1048576 ))MB/$(( (RX2-RX1)/10485760 ))MBps"'),
    ("Log", 'tail -20 ' + LOG + ' 2>/dev/null; echo "---OUT---"; tail -15 /tmp/hf_fleurs_final.out 2>/dev/null'),
]

for title, cmd in checks:
    print("\n--- " + title + " ---")
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=25)
    out = stdout.read().decode().strip()
    if out:
        print(out)

ssh.close()
