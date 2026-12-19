import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

def r(cmd, timeout=60):
    try:
        i, o, e = ssh.exec_command(cmd, timeout=timeout)
        return o.read().decode('utf-8', errors='replace').strip()
    except Exception as ex:
        return f"ERR: {ex}"

MONITOR_LOG = "NAS_VOLUME/科研素材/v42_infinite_dataset/monitor.log"

print("=" * 65)
print("MONITOR STATUS CHECK -", time.strftime('%H:%M:%S'))
print("=" * 65)

# Check if monitor is alive
pid = r("ps aux | grep auto_monitor | grep -v grep")
print(f"\n[1] Monitor进程:")
if pid and pid.strip():
    for line in pid.split('\n')[:3]:
        if line.strip():
            print(f"   {line[:120]}")
else:
    print("   ❌ Monitor未运行!")

# Read latest log (last 80 lines)
print(f"\n[2] 监控日志(最近80行):")
log = r(f"tail -80 {MONITOR_LOG}", timeout=15)
if log:
    for line in log.split('\n'):
        print(f"   {line}")
else:
    print("   (空)")

# Process count
py = r("ps aux | grep python3 | grep -v grep | wc -l")
wg = r("ps aux | grep wget | grep -v grep | wc -l")
print(f"\n[3] 当前进程: Python={py}, Wget={wg}")

# Disk
disk = r("df -h NAS_VOLUME/ | tail -1")
print(f"[4] 磁盘: {disk}")

ssh.close()
