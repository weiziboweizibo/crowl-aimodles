import paramiko
import time
import base64

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

print("=== Final Download Push ===\n")

FLEURS = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs"

# Write a self-contained Python script that does everything on NAS
script = '''import json, os, subprocess, sys, time, urllib.request

MIRROR = "https://hf-mirror.com"
REPO = "google/fleurs"
LOCAL = "''' + FLEURS + '''"
LOG = "/tmp/fleurs_direct_dl.log"

def log(msg):
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    open(LOG, "a").write(line + "\\n")

log("="*50)
log("DIRECT DOWNLOAD START")
log("="*50)

# Step 1: Get file list from mirror API
log("Fetching file list from hf-mirror API...")
try:
    url = f"{MIRROR}/api/datasets/{REPO}"
    req = urllib.request.Request(url)
    resp = urllib.request.urlopen(req, timeout=30)
    data = json.loads(resp.read().decode())
    siblings = data.get("siblings", [])
    log(f"API returned {len(siblings)} files")
except Exception as e:
    log(f"API failed: {e}")
    # Fallback: use known FLEURS structure
    log("Using fallback file list...")
    siblings = []

# Step 2: Find missing files
missing = []
if siblings:
    for s in siblings:
        rf = s.get("rfilename", "")
        if not rf:
            continue
        local_path = os.path.join(LOCAL, rf)
        if os.path.exists(local_path):
            sz = os.path.getsize(local_path)
            if sz > 1000:  # reasonable size
                continue
        missing.append(rf)
    
    log(f"Missing files: {len(missing)}/{len(siblings)}")
    for m in missing[:20]:
        log(f"  -> {m}")
    if len(missing) > 20:
        log(f"  ... and {len(missing)-20} more")
else:
    # Fallback: check specific known missing patterns
    log("Checking known missing patterns...")
    # Check all expected parquet files
    pdir = os.path.join(LOCAL, "parquet-data", "all")
    if os.path.isdir(pdir):
        for i in range(17):
            fn = f"test-{i:05d}-of-00017.parquet"
            fp = os.path.join(pdir, fn)
            if not os.path.exists(fp):
                missing.append(f"parquet-data/all/{fn}")
                log(f"  Missing parquet: {fn}")
        for i in range(57):
            fn = f"train-{i:05d}-of-00057.parquet"
            fp = os.path.join(pdir, fn)
            if not os.path.exists(fp):
                missing.append(f"parquet-data/all/{fn}")
                log(f"  Missing parquet: {fn}")

# Step 3: Download missing files with curl (multi-connection)
if not missing:
    log("ALL FILES PRESENT! Nothing to download.")
else:
    log(f"Starting download of {len(missing)} files with curl...")
    
    downloaded = 0
    failed = []
    
    for idx, rel_path in enumerate(missing):
        url = f"{MIRROR}/datasets/{REPO}/resolve/main/{rel_path}"
        local_path = os.path.join(LOCAL, rel_path)
        
        # Ensure dir exists
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        
        log(f"[{idx+1}/{len(missing)}] Downloading: {rel_path}")
        
        # Use curl with resume (-C -) and multi-connection feel via range
        try:
            # First try: simple curl with resume
            result = subprocess.run([
                "curl", "-L", "-f", "--connect-timeout", "15",
                "--max-time", "600", "-C", "-", "-o", local_path,
                "--retry", "3", "--retry-delay", "5",
                url
            ], capture_output=True, text=True, timeout=620)
            
            if result.returncode == 0 and os.path.exists(local_path):
                sz = os.path.getsize(local_path)
                log(f"  OK ({sz//1048576}MB)")
                downloaded += 1
            else:
                log(f"  FAIL: {result.stderr[:200] if result.stderr else 'unknown'}")
                failed.append(rel_path)
                
        except Exception as e:
            log(f"  ERROR: {e}")
            failed.append(rel_path)
    
    log("\\n" + "="*50)
    log(f"DONE: {downloaded}/{len(missing)} downloaded, {len(failed)} failed")
    if failed:
        for f in failed:
            log(f"  FAILED: {f}")
'''

encoded = base64.b64encode(script.encode('utf-8')).decode()

# Write script
cmd = 'echo ' + encoded + ' | base64 -d > /tmp/fleurs_direct.py && echo WRITTEN'
stdin, stdout, stderr = ssh.exec_command(cmd, timeout=10)
print("[1] Script: " + stdout.read().decode().strip())

# Run in background
PY = "/usr/bin/python3"
run_cmd = (
    'export HF_ENDPOINT="https://hf-mirror.com"\n'
    'nohup ' + PY + ' /tmp/fleurs_direct.py > /tmp/fleurs_direct.out 2>&1 &\n'
    'echo PID=$!\n'
)
stdin, stdout, stderr = ssh.exec_command(run_cmd, timeout=15)
pid_out = stdout.read().decode().strip()

if pid_out and "PID=" in pid_out:
    dl_pid = pid_out.split("PID=")[1].strip()
    print("\n[2] Download PID=" + dl_pid)
else:
    print("\n[2] Raw: " + pid_out[:300])
    dl_pid = None

# Wait and verify
print("\n[3] Waiting 25s...")
time.sleep(25)

checks = [
    ("Process", ('ps -p ' + dl_pid + ' -o pid,state,%cpu,rss,etime 2>/dev/null || echo DEAD') if dl_pid else ("Process", "echo NO_PID")),
    ("Net 8s", 'RX1=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); sleep 8; RX2=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); echo "$(( (RX2-RX1)/1048576 ))MB/$(( (RX2-RX1)/10485760 ))MBps"'),
    ("Log", 'tail -30 /tmp/fleurs_direct.log 2>/dev/null'),
]

for title, cmd in checks:
    print("\n--- " + title + " ---")
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=25)
    out = stdout.read().decode().strip()
    if out:
        print(out)

ssh.close()
