import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

print("=== Python Direct Download Strategy ===\n")

# Step 1: Kill stuck HF CLI
print("[1] Killing stuck HF CLI...")
stdin, stdout, stderr = ssh.exec_command('kill 509301 2>/dev/null && echo KILLED || echo ALREADY_DEAD', timeout=10)
print("  " + stdout.read().decode().strip())

# Step 2: Create and run a Python download script that uses huggingface_hub directly
# This avoids the CLI's tree listing issue
python_script = r'''
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_URL"] = "https://hf-mirror.com"

from huggingface_hub import snapshot_download, HfApi
import sys

repo_id = "google/fleurs"
local_dir = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs"
log_file = "/tmp/hf_fleurs_python.log"

def log(msg):
    with open(log_file, "a") as f:
        f.write(msg + "\n")
    print(msg)

log("=" * 60)
log(f"Starting FLEURS download via Python API")
log(f"Repo: {repo_id}")
log(f"Dir: {local_dir}")
log("=" * 60)

try:
    log("Calling snapshot_download...")
    
    result = snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=local_dir,
        local_dir_use_symlinks=False,
        max_workers=6,
        resume_download=True,
        etag_timeout=30,
        token=None,
        # retry on failure
        retries=5,
    )
    
    log(f"SUCCESS! Downloaded to: {result}")
    
except Exception as e:
    log(f"ERROR: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
'''

# Write the Python script to NAS
encoded = __import__('base64').b64encode(python_script.encode('utf-8')).decode()
write_cmd = 'echo ' + encoded + ' | base64 -d > /tmp/download_fleurs.py && echo WRITTEN'
stdin, stdout, stderr = ssh.exec_command(write_cmd, timeout=10)
print("\n[2] Writing Python download script...")
print("  " + stdout.read().decode().strip())

# Step 3: Run it in background with nohup
print("\n[3] Launching Python download (background)...")
run_cmd = '''export PATH="/REDACTED_HOME/.local/bin:$PATH"
nohup /REDACTED_HOME/.local/bin/python3 /tmp/download_fleurs.py \\
    > /tmp/hf_fleurs_python.out 2>&1 &
echo "PY_PID=$!"
'''
stdin, stdout, stderr = ssh.exec_command(run_cmd, timeout=15)
pid_result = stdout.read().decode().strip()

if pid_result and "PY_PID=" in pid_result:
    py_pid = pid_result.split("PY_PID=")[1].strip()
    print("  Launched PID=" + py_pid)
else:
    print("  Raw: " + pid_result[:300])
    py_pid = None

# Step 4: Wait and verify
print("\n[4] Waiting 20s for startup...")
time.sleep(20)

checks = [
    ("Process", ('ps -p ' + py_pid + ' -o pid,state,%cpu,rss,etime 2>/dev/null || echo DEAD') if py_pid else ("Process", "echo NO_PID")),
    ("Net 8s", 'RX1=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); sleep 8; RX2=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); echo "$(( (RX2-RX1)/1048576 ))MB/$(( (RX2-RX1)/10485760 ))MBps"'),
    ("Python log", 'tail -25 /tmp/hf_fleurs_python.log 2>/dev/null || echo NO_LOG'),
    ("Python stdout", 'tail -20 /tmp/hf_fleurs_python.out 2>/dev/null || echo NO_OUT'),
]

for title, cmd in checks:
    print("\n--- " + title + " ---")
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=20)
    out = stdout.read().decode().strip()
    if out:
        print(out)

ssh.close()

print("\n" + "="*55)
print(f"PYTHON PID={py_pid or '?'}")
print("Monitor: tail -f /tmp/hf_fleurs_python.log /tmp/hf_fleurs_python.out")
print("="*55)
