import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

print("=== Find Incomplete + ARIA2C BLITZ ===\n")

FLEURS = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs"
ARIA2C = "NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c"
ARIA_LIB = "NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib"

# Step 1: Find all incomplete/small files across entire FLEURS directory
print("[1] Scanning for incomplete files (<100KB = likely incomplete)...")
scan_cmd = r'''
cd "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs"

echo "=== Incomplete .incomplete files ==="
find .cache -name "*.incomplete" 2>/dev/null | wc -l
find .cache -name "*.incomplete" 2>/dev/null

echo ""
echo "=== Very small files (<10KB) in data/ ==="
find data/ -type f -size -10240c 2>/dev/null | head -30
SMALL=$(find data/ -type f -size -10240c 2>/dev/null | wc -l)
echo "Total small (<10KB): $SMALL"

echo ""
echo "=== Zero-byte files ==="
find data/ parquet-data/ -type f -size 0 2>/dev/null | head -20
ZERO=$(find data/ parquet-data/ -type f -size 0 2>/dev/null | wc -l)
echo "Total zero-byte: $ZERO"

echo ""
echo "=== Total size summary ==="
du -sh .
du -sh data/
du -sh parquet-data/
'''

stdin, stdout, stderr = ssh.exec_command(scan_cmd, timeout=30)
print(stdout.read().decode())

# Step 2: Build URL list of ONLY small/incomplete files and launch aria2c
print("\n[2] Building URL list of incomplete files + launching aria2c...")

build_and_launch = r'''
MIRROR="https://hf-mirror.com"
BASE="NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs"
> /tmp/aria2_incomplete_urls.txt
COUNT=0

# Find small data files (likely incomplete downloads)
find "$BASEDATA_ROOT" -type f -size -1048576c 2>/dev/null | while read F; do
    REL="${F#$BASE/}"
    # Skip metadata/cache files
    [[ "$REL" == .cache/* ]] && continue
    
    echo "${MIRROR}/datasets/google/fleurs/resolve/main/${REL}" >> /tmp/aria2_incomplete_urls.txt
    COUNT=$((COUNT+1))
done

# Also find any actual .incomplete files  
find "$BASE/.cache" -name "*.incomplete" 2>/dev/null | while read INC; do
    REL="${INC#$BASE/.cache/huggingface/download/}"
    REL="${REL%.incomplete}"
    echo "${MIRROR}/datasets/google/fleurs/resolve/main/${REL}" >> /tmp/aria2_incomplete_urls.txt
    COUNT=$((COUNT+1))
done

TOTAL=$(wc -l < /tmp/aria2_incomplete_urls.txt)
echo "Files to re-download: $TOTAL"
head -5 /tmp/aria2_incomplete_urls.txt

if [ "$TOTAL" -gt 0 ]; then
    echo ""
    echo "Launching aria2c..."
    export LD_LIBRARY_PATH="NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib:$LD_LIBRARY_PATH"
    
    nohup NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c \
        -x 32 -s 32 -j 32 \
        -k 4M --min-split-size=512K \
        --max-concurrent-downloads=32 \
        --split=32 \
        -c --allow-overwrite=true \
        --check-certificate=false \
        --file-allocation=none \
        --summary-interval=5 \
        --console-log-level=notice \
        --max-tries=3 --retry-wait=2 \
        --timeout=20 --connect-timeout=10 \
        --input-file=/tmp/aria2_incomplete_urls.txt \
        --log=/tmp/aria2_blitz.log \
        > /tmp/aria2_blitz.out 2>&1 &
    
    echo "ARIA_PID=$!"
else
    echo "Nothing to download!"
fi
'''

stdin, stdout, stderr = ssh.exec_command(build_and_launch, timeout=30)
result = stdout.read().decode()
print(result)

if "ARIA_PID=" in result:
    aria_pid = result.split("ARIA_PID=")[1].strip().split('\n')[0]
else:
    aria_pid = None

# Step 3: Wait and measure speed
print("\n[3] Waiting 25s then measuring speed...")
time.sleep(25)

checks = [
    ("aria2c", ('ps -p ' + aria_pid + ' -o pid,state,%cpu,rss,etime 2>/dev/null || echo DEAD') if aria_pid else ("aria2c", "echo NO_PID")),
    ("Net 15s", 'RX1=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); sleep 15; RX2=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); MB=$(( (RX2-RX1)/1048576 )); echo "${MB}MB in 15s (~$((MB/15)) MB/s)"'),
    ("aria2 active", 'grep -E "(DL:|speed|%|#|OK|ERR)" /tmp/aria2_blitz.log 2>/dev/null | tail -20'),
]

for title, cmd in checks:
    print("\n--- " + title + " ---")
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=30)
    out = stdout.read().decode().strip()
    if out:
        print(out)

ssh.close()
print(f"\nPID={aria_pid}")
