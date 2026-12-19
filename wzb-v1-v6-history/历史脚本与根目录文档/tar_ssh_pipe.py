import subprocess
import time

print("=" * 65)
print("方案D: tar+SSH管道传输 (避开rsync所有问题)")
print(time.strftime('%H:%M:%S'))
print("=" * 65)

tar_cmd = r'''
set -e

echo "=== 第1步: 确认挂载 ==="
if ! mountpoint -q DISK_ROOT; then
    mount /dev/sda1 DISK_ROOT 2>/dev/null || ntfs-3g /dev/sda1 DISK_ROOT -o force 2>/dev/null || true
fi
df -h DISK_ROOT | tail -1

TARGET="DISK_ROOT/v42_dataset_raw"
mkdir -p "$TARGET"

echo ""
echo "=== 第2步: 清理旧进程 ==="
pkill -f "rsync.*REDACTED_USER" 2>/dev/null || true
pkill -f "tar.*nas_raw" 2>/dev/null || true
sleep 2

echo ""
echo "=== 第3步: 测试NAS SSH + tar可用性 ==="
ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 REDACTED_USER@REDACTED_NAS_HOST "
    echo 'SSH_OK'
    which tar && echo 'TAR_OK'
    du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/ 2>/dev/null | head -1
    ls NAS_VOLUME/科研素材/v42_infinite_dataset/raw/ 2>/dev/null | wc -l
    echo '个顶层目录'
" 2>&1

echo ""
echo "=== 第4步: 启动tar+SSH管道后台传输 ==="
echo "命令: ssh NAS 'tar cf - raw/' > | tar xf - -C $TARGET"
echo "源: NAS:NAS_VOLUME/科研素材/v42_infinite_dataset/raw/"
echo "目标: $TARGET/"

mkdir -p /var/log/rsync_nas

# 核心命令: 通过SSH到NAS执行tar打包, 管道传回本地解包
# nohup bash -c '...' 确保断开SSH后继续运行
nohup bash -c '
    echo "[START] $(date)" >> /var/log/rsync_nas/tar_progress.log
    ssh -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -o ServerAliveCountMax=9999 \
        REDACTED_USER@REDACTED_NAS_HOST \
        "cd NAS_VOLUME/科研素材/v42_infinite_dataset && tar cf - --exclude=nas_download_scripts --exclude=\"*.pyc\" --exclude=__pycache__ --exclude=.git raw/" \
        | tar xf - -C '"$TARGET"' \
        2>> /var/log/rsync_nas/tar_progress.log
    EC=$?
    echo "[END] $(date) exit_code=$EC" >> /var/log/rsync_nas/tar_progress.log
' > /dev/null 2>&1 &

TAR_PID=$!
echo $TAR_PID > /var/log/rsync_nas/tar.pid
echo "tar管道PID: $TAR_PID"

# 等待启动
sleep 20

echo ""
echo "=== 状态检查 ==="
if kill -0 $TAR_PID 2>/dev/null; then
    echo "✅ tar传输运行中! PID=$TAR_PID"
    ps aux | grep -E "[t]ar|[s]sh.*REDACTED_USER" | grep -v grep | head -10
else
    echo "❌ 进程已退出, 检查日志:"
    cat /var/log/rsync_nas/tar_progress.log 2>/dev/null | tail -20
fi

echo ""
echo "=== 目标目录状态 ==="
du -sh "$TARGET/" 2>/dev/null
ls "$TARGET/" 2>/dev/null | head -15
df -h DISK_ROOT | tail -1

echo ""
echo "=== DONE ==="
'''

result = subprocess.run(
    ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
     '-o', 'ConnectTimeout=90', 'REDACTED_USER@REDACTED_GPU_HOST', tar_cmd],
    capture_output=True, text=True, timeout=180,
    stdin=subprocess.DEVNULL
)

output = result.stdout.strip()
err = result.stderr.strip()
print(f"\n{output}")
if err:
    for l in err.split('\n'):
        if l.strip() and 'warning' not in l.lower() and 'permanently' not in l.lower() and 'host key' not in l.lower():
            print(f"  {l}")
