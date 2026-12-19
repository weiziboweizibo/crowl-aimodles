import paramiko
import time
import base64

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

print("=== Script-Based ARIA2C Launch ===\n")

ARIA2C = "NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c"
ARIA_LIB = "NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib"

# Write a shell script to NAS that launches aria2c
script = '''#!/bin/bash
export LD_LIBRARY_PATH="''' + ARIA_LIB + ''':$LD_LIBRARY_PATH"

LOG="/tmp/aria2_final.log"
OUT="/tmp/aria2_final.out"

echo "[$(date)] Starting aria2c for FLEURS" > "$OUT"
echo "URLs: $(wc -l < /tmp/aria2_incomplete_urls.txt)" >> "$OUT"

''' + ARIA2C + ''' \
    -x 16 -s 16 -j 16 \
    -k 4M --min-split-size=512K \
    --max-concurrent-downloads=16 \
    -c --allow-overwrite=true \
    --check-certificate=false \
    --file-allocation=none \
    --summary-interval=5 \
    --console-log-level=notice \
    --max-tries=3 --retry-wait=2 \
    --timeout=20 --connect-timeout=10 \
    --input-file=/tmp/aria2_incomplete_urls.txt \
    --log="$LOG" \
    >> "$OUT" 2>&1

echo "[$(date)] aria2c exited with code: $?" >> "$OUT"
'''

encoded = base64.b64encode(script.encode('utf-8')).decode()
write_cmd = 'echo ' + encoded + ' | base64 -d > /tmp/run_aria2.sh && chmod +x /tmp/run_aria2.sh && echo WRITTEN'
stdin, stdout, stderr = ssh.exec_command(write_cmd, timeout=10)
print("[1] Script written: " + stdout.read().decode().strip())

# Execute the script with nohup in a way that persists
print("\n[2] Executing...")
exec_cmd = 'nohup bash /tmp/run_aria2.sh > /dev/null 2>&1 & echo $!'
stdin, stdout, stderr = ssh.exec_command(exec_cmd, timeout=10)
pid_out = stdout.read().decode().strip()
print("  Result: " + pid_out)

if pid_out.isdigit():
    aria_pid = pid_out
else:
    aria_pid = None

# Wait longer this time
print("\n[3] Waiting 25s...")
time.sleep(25)

# Check
checks = [
    ("Process", ('ps -p ' + aria_pid + ' -o pid,state,%cpu,rss,etime 2>/dev/null || echo DEAD') if aria_pid else ("Process", "echo NO_PID")),
    ("Out file", "cat /tmp/aria2_final.out 2>/dev/null"),
    ("Log file", "tail -20 /tmp/aria2_final.log 2>/dev/null"),
    ("Net 10s", 'RX1=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); sleep 10; RX2=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); echo "$(( (RX2-RX1)/1048576 ))MB/$(( (RX2-RX1)/10485760 ))MBps"'),
]

for title, cmd in checks:
    print("\n--- " + title + " ---")
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=25)
    print(stdout.read().decode().strip() or "(empty)")

ssh.close()
print(f"\nPID={aria_pid}")
