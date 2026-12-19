import subprocess
import time

print("=" * 65)
print("策略E: 按子目录逐个tar传输 (避免单次遍历5.7TB)")
print(time.strftime('%H:%M:%S'))
print("=" * 65)

# 先杀掉当前卡住的全量tar
cmd = r'''
echo "=== 停止旧进程 ==="
PID=$(cat /var/log/rsync_nas/tar_full.pid 2>/dev/null)
[ -n "$PID" ] && kill $PID 2>/dev/null && echo "已停止 PID=$PID" || echo "无旧进程"
pkill -f "tar cf.*raw/" 2>/dev/null; sleep 2

echo ""
echo "=== 当前已有数据 ==="
du -sh DISK_ROOT/v42_dataset_raw/ 2>/dev/null
ls DISK_ROOT/v42_dataset_raw/ 2>/dev/null | tr '\n' ' '
echo ""

echo ""
echo "=== 获取NAS子目录列表 ==="
ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 REDACTED_USER@REDACTED_NAS_HOST \
    "ls -1 NAS_VOLUME/科研素材/v42_infinite_dataset/raw/" 2>&1
'''

r = subprocess.run(
    ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
     '-o', 'ConnectTimeout=20', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
    capture_output=True, text=True, timeout=30,
    stdin=subprocess.DEVNULL
)
print(r.stdout.strip())
