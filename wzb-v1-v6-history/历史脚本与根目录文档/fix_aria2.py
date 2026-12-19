import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

print("=== ARIA2C Fix + Acceleration ===\n")

FLEURS_DIR = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs"
ARIA2C = "NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c"
ARIA_LIB = "NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib"
INC_FILE = f'{FLEURS_DIR}/.cache/huggingface/download/parquet-data/all/F4xaDu6I1XUUPtkvpLKt5XX5Fs8=.d868edc0e75d3f55c67da62a9044e37699993ed09a6842e81571651ac87d7781.incomplete'

# Step 1: Read incomplete file to find real URL
print("[1] Reading incomplete file metadata...")
cmds = f"""
echo "--- File size ---"
ls -la "{INC_FILE}" 2>/dev/null || echo "FILE_GONE"

echo "--- File head (URL hint) ---"
head -c 2000 "{INC_FILE}" 2>/dev/null | strings | head -20

echo "--- File as text ---"""
stdin, stdout, stderr = ssh.exec_command(cmds, timeout=15)
print(stdout.read().decode())

# Step 2: Check HF CLI log to see what URLs it uses
print("\n[2] Checking HF CLI log for active downloads...")
log_cmd = 'tail -50 /tmp/hf_fleurs_v4.log 2>/dev/null | grep -iE "(url|http|download|fetching|file)" | tail -20'
stdin, stdout, stderr = ssh.exec_command(log_cmd, timeout=10)
print(stdout.read().decode() or "(no matches)")

# Step 3: Check current download speed of HF CLI alone
print("\n[3] Current HF CLI speed (10s sample)...")
speed_cmd = """RX1=$(cat /proc/net/dev | grep eth0 | awk '{print $2}'); sleep 10; RX2=$(cat /proc/net/dev | grep eth0 | awk '{print $2}'); MB=$(( (RX2-RX1)/1048576 )); echo "${MB}MB in 10s = $(( MB/10 )) MB/s""" 
stdin, stdout, stderr = ssh.exec_command(speed_cmd, timeout=25)
print(stdout.read().decode())

# Step 4: Try alternative - launch a SECOND HF CLI process for remaining files
# Use different --include patterns to parallelize
print("\n[4] Strategy: Launch additional HF workers for remaining files...")

# Check how many files are left to download
left_cmd = f"""
echo "--- Incomplete files ---"
find {FLEURS_DIR}/.cache -name '*.incomplete' 2>/dev/null | wc -l
echo "--- Total expected files in repo ---"
find {FLEURS_DIR}DATA_ROOT -type f 2>/dev/null | wc -l
find {FLEURS_DIR}/parquet-data -type f 2>/dev/null | wc -l
echo "--- HF Process status ---"
ps -p 503218 -o pid,state,%cpu,rss,etime 2>/dev/null
"""
stdin, stdout, stderr = ssh.exec_command(left_cmd, timeout=15)
print(stdout.read().decode())

ssh.close()
