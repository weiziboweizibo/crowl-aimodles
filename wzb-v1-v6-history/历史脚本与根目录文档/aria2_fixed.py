import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

print("=== ARIA2C FIXED (x=16 max!) ===\n")

ARIA2C = "NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c"
ARIA_LIB = "NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib"
FLEURS = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs"

# Kill any old aria2c we started
print("[1] Cleaning up...")
stdin, stdout, stderr = ssh.exec_command('pkill -f "aria2.*test_urls" 2>/dev/null; pkill -f "aria2.*incomplete" 2>/dev/null; echo done', timeout=5)
print("  " + stdout.read().decode().strip())

# Launch with CORRECT parameters (x=16 is MAX for this aria2c version!)
print("\n[2] Launching aria2c with x=16, j=16 for 197 files...")

launch_cmd = (
    'export LD_LIBRARY_PATH="' + ARIA_LIB + ':$LD_LIBRARY_PATH"\n'
    'cd /tmp\n'  # Use /tmp as base dir to avoid path issues
    'nohup ' + ARIA2C + '\n'
    '    -x 16\n'          # MAX allowed! (was causing crash with 32)
    '    -s 16\n'          
    '    -j 16\n'          # 16 concurrent downloads
    '    -k 4M\n'           # 4MB chunk
    '    --min-split-size=512K\n'
    '    --max-concurrent-downloads=16\n'
    '    -c\n'              # continue
    '    --allow-overwrite=true\n'
    '    --check-certificate=false\n'
    '    --file-allocation=none\n'
    '    --summary-interval=5\n'
    '    --console-log-level=notice\n'
    '    --max-tries=3\n'
    '    --retry-wait=2\n'
    '    --timeout=20\n'
    '    --connect-timeout=10\n'
    '    --input-file=/tmp/aria2_incomplete_urls.txt\n'
    '    --log=/tmp/aria2_fixed.log\n'
    '    > /tmp/aria2_fixed.out 2>&1 &\n'
    'echo "ARIA_PID=$!"\n'
)

stdin, stdout, stderr = ssh.exec_command(launch_cmd, timeout=20)
pid_result = stdout.read().decode().strip()

if "ARIA_PID=" in pid_result:
    aria_pid = pid_result.split("ARIA_PID=")[1].strip()
    print("  PID=" + aria_pid)
else:
    print("  Raw: " + pid_result[:400])
    aria_pid = None

# Wait and verify
print("\n[3] Waiting 20s...")
time.sleep(20)

checks = [
    ("Process", ('ps -p ' + aria_pid + ' -o pid,state,%cpu,rss,etime 2>/dev/null || echo DEAD') if aria_pid else ("Process", "echo NO_PID")),
    ("Net speed 10s", 'RX1=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); sleep 10; RX2=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); echo "$(( (RX2-RX1)/1048576 ))MB/$(( (RX2-RX1)/10485760 ))MBps"'),
    ("Active downloads", 'grep -E "(DL:|#|OK|ERR)" /tmp/aria2_fixed.log 2>/dev/null | tail -25'),
]

for title, cmd in checks:
    print("\n--- " + title + " ---")
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=25)
    out = stdout.read().decode().strip()
    if out:
        print(out)

ssh.close()
print(f"\n{'='*55}\nPID={aria_pid}\nMonitor: tail -f /tmp/aria2_fixed.log\n{'='*55}")
