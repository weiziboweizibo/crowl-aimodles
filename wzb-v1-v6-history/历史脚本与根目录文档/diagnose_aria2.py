import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

print("=== ARIA2C Crash Diagnosis ===\n")

cmds = [
    ("aria2 out", "cat /tmp/aria2_blitz.out 2>/dev/null"),
    ("aria2 log", "cat /tmp/aria2_blitz.log 2>/dev/null"),
    ("aria2 err (if any)", "ls -la /tmp/aria2_blitz.* 2>/dev/null"),
    ("URL sample", "head -3 /tmp/aria2_incomplete_urls.txt; wc -l /tmp/aria2_incomplete_urls.txt"),
    ("Test aria2c manually", r'''
export LD_LIBRARY_PATH="NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib:$LD_LIBRARY_PATH"
NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c \
    -x 8 -s 8 -j 4 -k 2M \
    --console-log-level=debug \
    -d /tmp/aria2_manual_test \
    "https://hf-mirror.com/datasets/google/fleurs/resolve/mainDATA_ROOT/bg_bg/dev.tsv" \
    2>&1 | head -30
'''),
]

for title, cmd in cmds:
    print("--- " + title + " ---")
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=20)
    print(stdout.read().decode()[:800] or "(empty)")
    print()

# Try running aria2c with simpler options in the correct directory
print("[2] Trying simplified aria2c launch...")
simple_cmd = r'''
export LD_LIBRARY_PATH="NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib:$LD_LIBRARY_PATH"

cd /tmp

# Write a simple URL file with just 3 test URLs
echo "https://hf-mirror.com/datasets/google/fleurs/resolve/mainDATA_ROOT/bg_bg/dev.tsv" > /tmp/test_urls.txt
echo "https://hf-mirror.com/datasets/google/fleurs/resolve/mainDATA_ROOT/bg_bg/test.tsv" >> /tmp/test_urls.txt  
echo "https://hf-mirror.com/datasets/google/fleurs/resolve/mainDATA_ROOT/wo_sn/dev.tsv" >> /tmp/test_urls.txt

echo "URLs: $(wc -l < /tmp/test_urls.txt)"

nohup NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c \
    -x 16 -s 16 -j 8 \
    -k 4M -c \
    --check-certificate=false \
    --input-file=/tmp/test_urls.txt \
    --dir=/tmp/aria2_simple_dl \
    --log=/tmp/aria2_simple.log \
    > /tmp/aria2_simple.out 2>&1 &

echo "PID=$!"
sleep 5
echo "--- Status ---"
ps aux | grep aria2 | grep -v grep | head -3
echo "--- Log tail ---"
tail -10 /tmp/aria2_simple.log 2>/dev/null
'''

stdin, stdout, stderr = ssh.exec_command(simple_cmd, timeout=25)
print(stdout.read().decode())

ssh.close()
