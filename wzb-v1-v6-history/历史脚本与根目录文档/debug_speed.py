import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

print("=== Debug + Direct Speed Test ===\n")

# Step 1: Check if URL list has content
print("[1] Checking URL list...")
cmds = [
    ("URL count", "wc -l /tmp/aria2_all_urls.txt 2>/dev/null"),
    ("URL content", "head -5 /tmp/aria2_all_urls.txt 2>/dev/null || echo EMPTY"),
    ("Missing langs", "cat /tmp/fleurs_miss_langs.txt 2>/dev/null | head -10"),
    ("Existing langs count", "ls -d NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleursDATA_ROOT/*/ 2>/dev/null | wc -l"),
    ("aria2 exit reason", "tail -20 /tmp/aria2_max.out 2>/dev/null; tail -10 /tmp/aria2_max.log 2>/dev/null"),
]

for title, cmd in cmds:
    print("--- " + title + " ---")
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=10)
    print(stdout.read().decode().strip() or "(empty)")
    print()

# Step 2: Test direct download speed to hf-mirror.com
print("[2] Testing download speed directly...")
speed_test = r'''
echo "--- Test 1: Small file from hf-mirror ---"
time curl -sL --connect-timeout 5 --max-time 15 \
    -o /dev/null -w "Speed: %{speed_download} bytes/sec\nSize: %{size_download} bytes\nTime: %{time_total}s\n" \
    "https://hf-mirror.com/datasets/google/fleurs/resolve/mainDATA_ROOT/af_za/dev.tsv" 2>&1

echo ""
echo "--- Test 2: Larger file (parquet) ---"
time curl -sL --connect-timeout 5 --max-time 20 \
    -o /dev/null -w "Speed: %{speed_download} bytes/sec\nSize: %{size_download} bytes\nTime: %{time_total}s\n" \
    -r 0-1048575 \  # First 1MB only
    "https://hf-mirror.com/datasets/google/fleurs/resolve/main/parquet-data/all/test-00000-of-00017.parquet" 2>&1

echo ""
echo "--- Test 3: aria2c single file test ---"
export LD_LIBRARY_PATH="NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib:$LD_LIBRARY_PATH"
NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c \
    -x 16 -s 16 -j 4 -k 4M \
    -d /tmp/aria2_test_dir \
    -o test_dev.tsv \
    "https://hf-mirror.com/datasets/google/fleurs/resolve/mainDATA_ROOT/af_za/dev.tsv" \
    --summary-interval=3 \
    --console-log-level=notice \
    2>&1 | head -15
'''

stdin, stdout, stderr = ssh.exec_command(speed_test, timeout=45)
print(stdout.read().decode())

ssh.close()
