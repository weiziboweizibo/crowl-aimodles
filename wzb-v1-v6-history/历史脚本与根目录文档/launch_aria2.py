import paramiko
import base64

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

print("=== ARIA2C Acceleration Setup ===\n")

FLEURS_DIR = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs"
ARIA2C = "NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c"
ARIA_LIB = "NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib"

# Step 1: Find all incomplete files with full paths
print("[1] Finding incomplete files...")
find_cmd = f'find "{FLEURS_DIR}/.cache" -name "*.incomplete" 2>/dev/null'
stdin, stdout, stderr = ssh.exec_command(find_cmd, timeout=15)
incomplete_files = stdout.read().decode().strip().split('\n')
print(f"  Found {len(incomplete_files)} incomplete file(s):")
for f in incomplete_files:
    if f.strip():
        print(f"    {f}")

# Step 2: For each incomplete file, extract the relative path and build URL
print("\n[2] Building download URLs...")
urls = []
for inc_file in incomplete_files:
    if not inc_file.strip():
        continue
    
    # Parse path: .../.cache/huggingface/download/<category>/<lang>/<filename>.incomplete
    parts = inc_file.replace(FLEURS_DIR + '/.cache/huggingface/download/', '').split('/')
    
    # The structure is: category/lang/filename.incomplete
    # We need to reconstruct the hf-mirror URL
    # For datasets: https://hf-mirror.com/datasets/google/fleurs/resolve/main/<relative_path>
    
    filename = parts[-1].replace('.incomplete', '')
    rel_path = '/'.join(parts[:-1]) + '/' + filename if len(parts) > 1 else filename
    
    url = f"https://hf-mirror.com/datasets/google/fleurs/resolve/main/{rel_path}"
    urls.append(url)
    print(f"  URL: {url}")

# Step 3: Create URL file for aria2c
if urls:
    url_file_content = '\n'.join(urls)
    
    # Write URL file via base64 to avoid encoding issues
    encoded = base64.b64encode(url_file_content.encode()).decode()
    write_cmd = f'mkdir -p /tmp/aria2_fleurs && echo {encoded} | base64 -d > /tmp/aria2_fleurs/urls.txt && echo "URL_FILE_OK"'
    stdin, stdout, stderr = ssh.exec_command(write_cmd, timeout=10)
    print(f"\n[3] URL file created: {stdout.read().decode().strip()}")

# Step 4: Launch aria2c with aggressive settings
print("\n[4] Launching aria2c acceleration...")
aria2_cmd = f"""
export LD_LIBRARY_PATH="{ARIA_LIB}:$LD_LIBRARY_PATH"

nohup {ARIA2C} \\
    -x 16 \\
    -s 16 \\
    -j 8 \\
    -k 1M \\
    --max-concurrent-downloads=8 \\
    --split=16 \\
    --min-split-size=4M \\
    --continue=true \\
    --allow-overwrite=true \\
    --check-certificate=false \\
    --auto-file-renaming=false \\
    --dir="{FLEURS_DIR}/.cache/huggingface/download" \\
    --input-file=/tmp/aria2_fleurs/urls.txt \\
    --log=/tmp/aria2_fleurs.log \\
    --log-level=notice \\
    --summary-interval=10 \\
    > /tmp/aria2_fleurs.out 2>&1 &

echo "ARIA_PID=$!"
"""

stdin, stdout, stderr = ssh.exec_command(aria2_cmd, timeout=20)
pid_result = stdout.read().decode().strip()
err_result = stderr.read().decode().strip()

if pid_result and "ARIA_PID=" in pid_result:
    aria_pid = pid_result.split("ARIA_PID=")[1].strip()
    print(f"  ✅ aria2c launched! PID={aria_pid}")
else:
    print(f"  stdout: {pid_result[:300]}")
    if err_result:
        print(f"  stderr: {err_result[:200]}")
    aria_pid = None

# Step 5: Wait and verify both processes
print("\n[5] Waiting 8s then verifying...")
import time
time.sleep(8)

verify_cmds = [
    ("HF Process", 'ps -p 503218 -o pid,state,%cpu,rss 2>/dev/null || echo "HF_DEAD"'),
]
if aria_pid:
    verify_cmds.append(("aria2c Process", f'ps -p {aria_pid} -o pid,state,%cpu,rss 2>/dev/null || echo "ARIA_DEAD"'))

verify_cmds.append(("Network (5s)", 
    'RX1=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); sleep 5; RX2=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); echo "$(( (RX2-RX1)/1048576 ))MB/$(( (RX2-RX1)/10485760 ))MBps"'))
verify_cmds.append(("aria2 log", 'tail -20 /tmp/aria2_fleurs.log 2>/dev/null || echo "NO_ARIA_LOG"'))

for title, cmd in verify_cmds:
    print(f"\n--- {title} ---")
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=20)
    out = stdout.read().decode().strip()
    if out:
        print(out)
    else:
        print("  (empty)")

ssh.close()
print("\n=== Done ===")
