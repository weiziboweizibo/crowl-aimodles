import subprocess
import time

print("=" * 60)
print("tar传输进度监控", time.strftime('%H:%M:%S'))
print("=" * 60)

cmd = r'''
echo "=== 进程状态 ==="
PID=$(cat /var/log/rsync_nas/tar_full.pid 2>/dev/null)
if [ -n "$PID" ] && kill -0 $PID 2>/dev/null; then
    echo "✅ tar传输运行中 PID=$PID"
else
    echo "❌ 进程不在运行"
fi
ps aux | grep -E "[t]ar|[s]sh.*REDACTED_USER" | grep -v grep | head -5

echo ""
echo "=== 数据量变化 ==="
du -sh DISK_ROOT/v42_dataset_raw/

echo ""
echo "=== 已传输的子目录 (按大小排序) ==="
du -sh DISK_ROOT/v42_dataset_raw/*/ 2>/dev/null | sort -rh | head -15

echo ""
echo "=== 磁盘空间 ==="
df -h DISK_ROOT | tail -1

echo ""
echo "=== 日志(最后5行) ==="
tail -5 /var/log/rsync_nas/tar_full.log 2>/dev/null
'''

r = subprocess.run(
    ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
     '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
    capture_output=True, text=True, timeout=30,
    stdin=subprocess.DEVNULL
)
print(r.stdout.strip())
