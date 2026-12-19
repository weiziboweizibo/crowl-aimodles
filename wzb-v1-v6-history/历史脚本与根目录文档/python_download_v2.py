import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

print("=== Find Python + Download ===\n")

# Step 1: Find all python binaries
print("[1] Finding Python...")
find_cmds = [
    'which python3 2>/dev/null || echo "no which"',
    'which python 2>/dev/null || echo "no which"', 
    'ls /REDACTED_HOME/.local/bin/python* 2>/dev/null || echo "no local bin py"',
    'NAS_VOLUME/@appstore/py3k11/bin/python3 --version 2>/dev/null || echo "py3k11 no"',
    'NAS_VOLUME/@appstore/py3k*/bin/python3 --version 2>/dev/null || echo "no py3k*"',
    'pip3 show huggingface_hub 2>/dev/null | grep -E "(Location|Version)" || echo "no hf_hub via pip3"',
]

for cmd in find_cmds:
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=10)
    out = stdout.read().decode().strip()
    if out:
        print("  " + out)

# Step 2: Use the system python3 (from py3k11 app)
print("\n[2] Launching with system Python...")

# Use the NAS's bundled Python
PY = "NAS_VOLUME/@appstore/py3k11/bin/python3"
python_script = '''import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_URL"] = "https://hf-mirror.com"
import sys
sys.path.insert(0, "/REDACTED_HOME/.local/lib/python3.11/site-packages")
try:
    from huggingface_hub import snapshot_download
except ImportError:
    print("Installing huggingface_hub...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--break-system-packages", "huggingface_hub>=0.25.0"])
    from huggingface_hub import snapshot_download

log_file = "/tmp/hf_fleurs_py.log"

def log(msg):
    with open(log_file, "a") as f:
        f.write(msg + "\\n")
    print(msg)

log("=" * 50)
log("Starting snapshot_download for google/fleurs")
log("=" * 50)

try:
    result = snapshot_download(
        repo_id="google/fleurs",
        repo_type="dataset",
        local_dir="NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs",
        local_dir_use_symlinks=False,
        max_workers=6,
        resume_download=True,
        etag_timeout=30,
        retries=5,
    )
    log(f"SUCCESS: {result}")
except Exception as e:
    log(f"ERROR: {type(e).__name__}: {e}")
'''

encoded = __import__('base64').b64encode(python_script.encode('utf-8')).decode()
write_cmd = 'echo ' + encoded + ' | base64 -d > /tmp/download_fleurs.py && chmod +x /tmp/download_fleurs.py && echo WRITTEN'
stdin, stdout, stderr = ssh.exec_command(write_cmd, timeout=10)
print("  Script: " + stdout.read().decode().strip())

# Run it
run_cmd = (
    'export PATH="/REDACTED_HOME/.local/bin:NAS_VOLUME/@appstore/py3k11/bin:$PATH"\n'
    'export LD_LIBRARY_PATH="NAS_VOLUME/@appstore/py3k11/lib:$LD_LIBRARY_PATH"\n'
    'export HF_ENDPOINT="https://hf-mirror.com"\n'
    'export HF_HUB_URL="https://hf-mirror.com"\n'
    'cd NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs\n'
    'nohup ' + PY + ' /tmp/download_fleurs.py > /tmp/hf_fleurs_py.out 2>&1 &\n'
    'echo "PY_PID=$!"\n'
)

stdin, stdout, stderr = ssh.exec_command(run_cmd, timeout=20)
pid_result = stdout.read().decode().strip()

if pid_result and "PY_PID=" in pid_result:
    py_pid = pid_result.split("PY_PID=")[1].strip()
    print("\n  Launched PID=" + py_pid)
else:
    print("\n  Raw: " + pid_result[:400])
    err = stderr.read().decode()
    if err:
        print("  stderr: " + err[:200])
    py_pid = None

# Wait and check
print("\n[3] Waiting 20s...")
time.sleep(20)

checks = [
    ("Process", ('ps -p ' + py_pid + ' -o pid,state,%cpu,rss,etime 2>/dev/null || echo DEAD') if py_pid else ("Process", "echo NO_PID")),
    ("Net 8s", 'RX1=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); sleep 8; RX2=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); echo "$(( (RX2-RX1)/1048576 ))MB/$(( (RX2-RX1)/10485760 ))MBps"'),
    ("Log", 'tail -30 /tmp/hf_fleurs_py.log 2>/dev/null; echo "---STDOUT---"; tail -20 /tmp/hf_fleurs_py.out 2>/dev/null'),
]

for title, cmd in checks:
    print("\n--- " + title + " ---")
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=25)
    out = stdout.read().decode().strip()
    if out:
        print(out)

ssh.close()
