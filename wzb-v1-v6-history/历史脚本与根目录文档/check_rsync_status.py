import subprocess
import time

print("=" * 60)
print("检查rsync状态", time.strftime('%H:%M:%S'))
print("=" * 60)

check_cmd = r'''
echo "=== rsync进程 ==="
ps aux | grep "[r]sync" | grep -v grep || echo "无rsync进程"

echo ""
echo "=== PID文件 ==="
cat /var/log/rsync_nas/rsync.pid 2>/dev/null || echo "无PID文件"

echo ""
echo "=== 日志(最后40行) ==="
tail -40 /var/log/rsync_nas/progress.log 2>/dev/null || echo "无日志"

echo ""
echo "=== 目标目录大小 ==="
du -sh DISK_ROOT/v42_dataset_raw/ 2>/dev/null || echo "目录不存在"

echo ""
echo "=== WDC磁盘空间 ==="
df -h DISK_ROOT | tail -1

echo ""
echo "=== 网络连接 ==="
ss -tnp | grep ":22" | grep ESTAB | wc -l
echo "个活跃SSH连接到NAS"
'''

result = subprocess.run(
    ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
     '-o', 'ConnectTimeout=15', 'REDACTED_USER@REDACTED_GPU_HOST', check_cmd],
    capture_output=True, text=True, timeout=60,
    stdin=subprocess.DEVNULL
)

print(result.stdout.strip())
err = result.stderr.strip()
if err:
    for l in err.split('\n'):
        if l.strip() and 'warning' not in l.lower() and 'permanently' not in l.lower():
            print(f"  [stderr] {l}")
