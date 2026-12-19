import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

print("=== Diagnosis + ARIA2C MAX ACCELERATION ===\n")

FLEURS = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs"
ARIA2C = "NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c"
ARIA_LIB = "NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib"

# Step 1: Check current state - why so slow?
print("[1] Current state...")
cmds = [
    ("Curl processes", "ps aux | grep curl | grep -v grep | wc -l; ps aux | grep curl | grep -v grep"),
    ("Net now", 'RX1=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); sleep 5; RX2=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); echo "$(( (RX2-RX1)/1024 ))KB/5s"'),
    ("DL log tail", "tail -10 /tmp/fleurs_lang_dl.log 2>/dev/null"),
    ("FLEURS size", "du -sh " + FLEURS),
]

for title, cmd in cmds:
    print("--- " + title + " ---")
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=15)
    print(stdout.read().decode().strip() or "(empty)")
    print()

# Step 2: Kill all slow curls and build URL list for aria2c
print("[2] Killing slow curls + building aria2c URL list...")
setup_cmd = r'''
# Kill all existing fleurs download processes
pkill -f 'curl.*fleurs' 2>/dev/null
pkill -f 'curl.*google' 2>/dev/null  
echo "Killed old processes"

# Build complete URL list for ALL missing files from missing languages
MIRROR="https://hf-mirror.com"
> /tmp/aria2_all_urls.txt

cat /tmp/fleurs_miss_langs.txt | while read LANG; do
    [ -z "$LANG" ] && continue
    [ "$LANG" = "metadata.zip" ] && continue  # skip invalid
    
    # Each language has 6 files
    for F in dev.tsv test.tsv train.tsv audio/dev.tar.gz audio/test.tar.gz audio/train.tar.gz; do
        REL="data/$LANG/$F"
        LOCAL="NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs/$REL"
        
        # Only add if missing or incomplete (< 1MB = probably incomplete)
        if [ ! -f "$LOCAL" ] || [ "$(stat -c%s "$LOCAL" 2>/dev/null)" -lt 1048576 ]; then
            echo "${MIRROR}/datasets/google/fleurs/resolve/main/${REL}" >> /tmp/aria2_all_urls.txt
        fi
    done
done

URL_COUNT=$(wc -l < /tmp/aria2_all_urls.txt)
echo "URLs to download: $URL_COUNT"
head -10 /tmp/aria2_all_urls.txt
'''

stdin, stdout, stderr = ssh.exec_command(setup_cmd, timeout=20)
print(stdout.read().decode())

# Step 3: Launch aria2c with MAXIMUM parallelism
print("\n[3] Launching aria2c with 16 connections x 32 concurrent...")

aria2_cmd = (
    'export LD_LIBRARY_PATH="' + ARIA_LIB + ':$LD_LIBRARY_PATH"\n'
    'cd "' + FLEURS + '"\n'
    'nohup ' + ARIA2C + '\n'
    '    -x 32\n'                    # 32 connections per file
    '    -s 32\n'                    # 32 splits per file  
    '    -j 32\n'                    # 32 concurrent downloads
    '    -k 8M\n'                     # 8MB chunk size
    '    --max-concurrent-downloads=32\n'
    '    --split=32\n'
    '    --min-split-size=1M\n'
    '    -c\n'                       # continue/resume
    '    --allow-overwrite=true\n'
    '    --check-certificate=false\n'
    '    --auto-file-renaming=false\n'
    '    --file-allocation=none\n'   # fastest allocation
    '    --summary-interval=5\n'
    '    --console-log-level=notice\n'
    '    --max-tries=5\n'
    '    --retry-wait=3\n'
    '    --timeout=30\n'
    '    --connect-timeout=15\n'
    '    --max-download-limit=0\n'
    '    --input-file=/tmp/aria2_all_urls.txt\n'
    '    --log=/tmp/aria2_max.log\n'
    '    > /tmp/aria2_max.out 2>&1 &\n'
    'echo "ARIA_PID=$!"\n'
)

stdin, stdout, stderr = ssh.exec_command(aria2_cmd, timeout=20)
pid_result = stdout.read().decode().strip()

if pid_result and "ARIA_PID=" in pid_result:
    aria_pid = pid_result.split("ARIA_PID=")[1].strip()
    print("  aria2c PID=" + aria_pid)
else:
    print("  Raw: " + pid_result[:400])
    aria_pid = None

# Step 4: Wait and verify with speed measurement
print("\n[4] Waiting 20s for startup...")
time.sleep(20)

checks = [
    ("aria2c status", ('ps -p ' + aria_pid + ' -o pid,state,%cpu,rss,etime 2>/dev/null || echo DEAD') if aria_pid else ("aria2c", "echo NO_PID")),
    ("Net speed 15s", 'RX1=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); sleep 15; RX2=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); MB=$(( (RX2-RX1)/1048576 )); echo "${MB}MB in 15s (~$((MB/15)) MB/s)"'),
    ("aria2 log (active downloads)", 'grep -E "(download|speed|progress|%|OK|ERR)" /tmp/aria2_max.log 2>/dev/null | tail -20'),
    ("aria2 summary", 'tail -30 /tmp/aria2_max.out 2>/dev/null'),
]

for title, cmd in checks:
    print("\n--- " + title + " ---")
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=30)
    out = stdout.read().decode().strip()
    if out:
        print(out)

ssh.close()
print("\n" + "="*55)
print(f"ARIA2C PID={aria_pid or '?'}")
print("Monitor: tail -f /tmp/aria2_max.log")
print("="*55)
