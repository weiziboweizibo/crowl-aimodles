import paramiko
import time
import base64

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

print("=== ARIA2C FINAL (ALL PARAMS CORRECT) ===\n")

ARIA2C = "NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c"
ARIA_LIB = "NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib"

# Write corrected script - ALL parameters within valid ranges
script = '''#!/bin/bash
export LD_LIBRARY_PATH="''' + ARIA_LIB + ''':$LD_LIBRARY_PATH"

''' + ARIA2C + ''' \
    -x 16 \
    -s 16 \
    -j 16 \
    -k 4M \
    --min-split-size=1M \
    --max-concurrent-downloads=16 \
    -c \
    --allow-overwrite=true \
    --check-certificate=false \
    --file-allocation=none \
    --summary-interval=5 \
    --console-log-level=notice \
    --max-tries=3 \
    --retry-wait=2 \
    --timeout=20 \
    --connect-timeout=10 \
    --input-file=/tmp/aria2_incomplete_urls.txt \
    --log=/tmp/aria2_final.log \
    > /tmp/aria2_final.out 2>&1

echo "EXIT=$?"
'''

encoded = base64.b64encode(script.encode('utf-8')).decode()
cmd = 'echo ' + encoded + ' | base64 -d > /tmp/run_aria2.sh && chmod +x /tmp/run_aria2.sh && bash /tmp/run_aria2.sh & echo "PID=$!"'
stdin, stdout, stderr = ssh.exec_command(cmd, timeout=15)
pid_out = stdout.read().decode().strip()
print("[1] Launched: " + pid_out)

aria_pid = pid_out if pid_out.isdigit() else None

print("\n[2] Waiting 25s...")
time.sleep(25)

checks = [
    ("Process", ('ps -p ' + aria_pid + ' -o pid,state,%cpu,rss,etime 2>/dev/null || echo DEAD') if aria_pid else ("Process", "echo NO_PID")),
    ("Out", "cat /tmp/aria2_final.out"),
    ("Log (active)", 'grep -E "(DL:|OK|ERR|#)" /tmp/aria2_final.log 2>/dev/null | tail -20'),
    ("Net 10s", 'RX1=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); sleep 10; RX2=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); echo "$(( (RX2-RX1)/1048576 ))MB/$(( (RX2-RX1)/10485760 ))MBps"'),
]

for title, c in checks:
    print("\n--- " + title + " ---")
    stdin, stdout, stderr = ssh.exec_command(c, timeout=25)
    print(stdout.read().decode().strip() or "(empty)")

ssh.close()
print(f"\n{'='*55}\nPID={aria_pid}\n{'='*55}")
