import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

print("=== Direct URL Download of Missing Files ===\n")

FLEURS_DIR = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs"
ARIA2C = "NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c"
ARIA_LIB = "NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib"

# Step 1: Get full file list from hf-mirror API and write to a file on NAS
print("[1] Getting file list + computing missing files...")

setup_cmd = r'''
# Get all expected files from HF mirror API
curl -s "https://hf-mirror.com/api/datasets/google/fleurs" | python3 -c "
import sys,json,os
d=json.load(sys.stdin)
siblings=d.get('siblings',[])
base="''' + FLEURS_DIR + '''"
files=[]
missing=[]
for s in siblings:
    rf=s.get('rfilename','')
    if not rf: continue
    local=os.path.join(base,rf)
    files.append(rf)
    if os.path.exists(local):
        pass # exists
    else:
        missing.append(rf)

print(f'Total: {len(files)}')
print(f'Missing: {len(missing)}')

# Write missing list
with open('/tmp/fleurs_missing.txt','w') as f:
    for m in missing:
        f.write(m+'\n')

# Write URL list for aria2c  
with open('/tmp/fleurs_urls.txt','w') as f:
    for m in missing:
        url='https://hf-mirror.com/datasets/google/fleurs/resolve/main/'+m
        f.write(url+'\n')

# Show first 20 missing
for m in missing[:30]:
    print(f'  MISSING: {m}')
if len(missing)>30:
    print(f'  ... and {len(missing)-30} more')
" 2>/dev/null
'''

stdin, stdout, stderr = ssh.exec_command(setup_cmd, timeout=30)
result = stdout.read().decode()
print(result)

# Step 2: Check how many missing and their sizes
print("\n[2] Missing file details...")
check_cmd = 'echo "Missing count:"; wc -l /tmp/fleurs_missing.txt 2>/dev/null; echo "URL count:"; wc -l /tmp/fleurs_urls.txt 2>/dev/null; echo "---First 5 missing---"; head -5 /tmp/fleurs_missing.txt'
stdin, stdout, stderr = ssh.exec_command(check_cmd, timeout=10)
print(stdout.read().decode())

# Step 3: Launch aria2c for ALL missing files with max acceleration
print("\n[3] Launching aria2c for ALL missing files...")
aria2_launch = (
    'export LD_LIBRARY_PATH="' + ARIA_LIB + ':$LD_LIBRARY_PATH"\n'
    'cd "' + FLEURS_DIR + '"\n'
    'nohup ' + ARIA2C + '\n'
    '    -x 16 -s 16 -j 16\n'          # 16 connections per file, 16 concurrent downloads
    '    -k 4M\n'                         # 4MB chunk size
    '    --max-concurrent-downloads=16\n'
    '    --split=16\n'
    '    --min-split-size=2M\n'
    '    -c\n'                             # continue/resume
    '    --allow-overwrite=true\n'
    '    --check-certificate=false\n'
    '    --auto-file-renaming=false\n'
    '    --file-allocation=falloc\n'
    '    --summary-interval=5\n'
    '    --console-log-level=notice\n'
    '    --input-file=/tmp/fleurs_urls.txt\n'
    '    --log=/tmp/aria2_fleurs_final.log\n'
    '    > /tmp/aria2_fleurs_final.out 2>&1 &\n'
    'echo "ARIA_PID=$!"\n'
)

stdin, stdout, stderr = ssh.exec_command(aria2_launch, timeout=20)
pid_result = stdout.read().decode().strip()

if pid_result and "ARIA_PID=" in pid_result:
    aria_pid = pid_result.split("ARIA_PID=")[1].strip()
    print("  aria2c PID=" + aria_pid)
else:
    print("  Raw: " + pid_result[:400])
    aria_pid = None

# Step 4: Wait and verify speed
print("\n[4] Waiting 15s for startup...")
time.sleep(15)

checks = [
    ("aria2c", ('ps -p ' + aria_pid + ' -o pid,state,%cpu,rss,etime 2>/dev/null || echo DEAD') if aria_pid else ("aria2c", "echo NO_PID")),
    ("Net 10s", 'RX1=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); sleep 10; RX2=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); MB=$(( (RX2-RX1)/1048576 )); echo "${MB}MB in 10s (~$((MB/10)) MB/s)"'),
    ("aria2 log", 'tail -25 /tmp/aria2_fleurs_final.log 2>/dev/null'),
]

for title, cmd in checks:
    print("\n--- " + title + " ---")
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=25)
    out = stdout.read().decode().strip()
    if out:
        print(out)

ssh.close()

print("\n" + "="*55)
print(f"ARIA_PID={aria_pid or '?'}")
print("Monitor: tail -f /tmp/aria2_fleurs_final.log")
print("="*55)
