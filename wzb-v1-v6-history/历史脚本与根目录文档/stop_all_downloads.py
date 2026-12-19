import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

def r(cmd, timeout=30):
    try:
        i, o, e = ssh.exec_command(cmd, timeout=timeout)
        return o.read().decode('utf-8', errors='replace').strip()
    except Exception as ex:
        return f"ERR: {ex}"

print("=" * 60)
print("STOPPING ALL DOWNLOADS -", time.strftime('%H:%M:%S'))
print("=" * 60)

# Count before
wg_before = r("ps aux | grep wget | grep -v grep | wc -l")
py_before = r("ps aux | grep python3 | grep -v grep | wc -l")
mon_before = r("ps aux | grep auto_monitor | grep -v grep | wc -l")

print(f"\n停止前:")
print(f"  Wget进程: {wg_before}")
print(f"  Python进程: {py_before}")
print(f"  Monitor进程: {mon_before}")

# Kill all download processes
print("\n正在停止...")

r("pkill -9 wget 2>/dev/null")
r("pkill -9 -f 'python3.*dl_' 2>/dev/null")
r("pkill -9 -f 'python3.*ds_' 2>/dev/null")
r("pkill -9 -f auto_monitor 2>/dev/null")
time.sleep(2)

# Verify all stopped
wg_after = r("ps aux | grep wget | grep -v grep | wc -l")
py_after = r("ps aux | grep python3 | grep -v grep | wc -l")
mon_after = r("ps aux | grep auto_monitor | grep -v grep | wc -l")

print(f"\n停止后:")
print(f"  Wget进程: {wg_after} {'✅ 全部停止' if int(wg_after)==0 else '⚠️ 还有残留'}")
print(f"  Python进程: {py_after} {'✅ 全部停止' if int(py_after)==0 else '⚠️ 还有残留'}")
print(f"  Monitor进程: {mon_after} {'✅ 已停止' if int(mon_after)==0 else '⚠️ 还在运行'}")

# Disk status
disk = r("df -h NAS_VOLUME/ | tail -1")
print(f"\n磁盘状态: {disk}")

ssh.close()
print("\n✅ 所有下载已停止!")
