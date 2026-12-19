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

BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw"
LOGDIR = f"{BASE}/../nas_download_scripts/logs"

print("=" * 70)
print("POST-RESTART VERIFICATION -", time.strftime('%H:%M:%S'))
print("=" * 70)

# 1. Count all download processes
py_procs = r("ps aux | grep python3 | grep -v grep | wc -l")
wget_procs = r("ps aux | grep wget | grep -v grep | wc -l")
total = int(py_procs) + int(wget_procs)
print(f"\n📊 进程统计:")
print(f"   Python3下载进程: {py_procs}")
print(f"   Wget下载进程: {wget_procs}")
print(f"   总计: {total}")

# 2. List active Python3 processes (show command)
if int(py_procs) > 0:
    print(f"\n🐍 活跃Python进程:")
    out = r("ps aux | grep python3 | grep -v grep")
    for line in out.split('\n'):
        if line.strip():
            # Show just the command part
            parts = line.split()
            cmd = ' '.join(parts[10:15]) if len(parts) > 10 else ' '.join(parts)
            print(f"   PID={parts[1]}: ...{cmd}...")

# 3. List active wget processes
if int(wget_procs) > 0:
    print(f"\n⬇️ 活跃Wget进程:")
    out = r("ps aux | grep wget | grep -v grep")
    for line in out.split('\n'):
        if line.strip():
            parts = line.split()
            print(f"   PID={parts[1]}: {' '.join(parts[10:])}")

# 4. Check recent log files (last 30 sec)
print(f"\n📝 最近日志更新 (<60s):")
out = r(f"find {LOGDIR} -name '*.log' -mmin -1 -type f 2>/dev/null | head -20")
if out and out != "":
    for logfile in out.split('\n'):
        if logfile.strip():
            tail = r(f"tail -1 '{logfile}'", timeout=5)
            fname = logfile.split('/')[-1]
            print(f"   [{fname}] {tail[:100]}")
else:
    print("   无最近更新的日志")

# 5. Check wget log files
print(f"\n📝 Wget日志:")
out = r("ls -lt /tmp/wget2_*.log 2>/dev/null | head -10")
if out:
    for line in out.split('\n'):
        if line.strip():
            logfile = line.split()[-1]
            size = r(f"wc -c < '{logfile}' 2>/dev/null", timeout=5)
            tail = r(f"tail -1 '{logfile}' 2>/dev/null", timeout=5)
            fname = logfile.split('/')[-1]
            print(f"   [{fname}] ({size}B) {tail[:80]}")

# 6. Quick disk check
disk = r("df -h NAS_VOLUME/ | tail -1")
print(f"\n💾 磁盘: {disk}")

# 7. Network speed sample
s1 = r("cat /proc/net/dev | head -3 | tail -1")
time.sleep(3)
s2 = r("cat /proc/net/dev | head -3 | tail -1")
try:
    p1, p2 = s1.split(), s2.split()
    if len(p1) >= 10 and len(p2) >= 10:
        sp = (int(p2[1]) - int(p1[1])) // 3
        if sp > 1024:
            if sp > 1048576:
                print(f"🌐 ⬇️ {sp/1048576:.1f} MB/s")
            else:
                print(f"🌐 ⬇️ {sp/1024:.1f} KB/s")
except:
    pass

ssh.close()
print("\n✅ 验证完成!")
