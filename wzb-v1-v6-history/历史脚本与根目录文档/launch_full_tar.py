import subprocess
import time

print("=" * 65)
print("启动全量tar+SSH管道传输 (5.7TB, nohup后台)")
print(time.strftime('%H:%M:%S'))
print("=" * 65)

full_cmd = r'''
set -e

echo "=== 准备 ==="
if ! mountpoint -q DISK_ROOT; then
    mount /dev/sda1 DISK_ROOT 2>/dev/null || ntfs-3g /dev/sda1 DISK_ROOT -o force 2>/dev/null || true
fi
mkdir -p /var/log/rsync_nas
TARGET="DISK_ROOT/v42_dataset_raw"
mkdir -p "$TARGET"

# 查看当前已有数据
echo "当前目标大小:"
du -sh "$TARGET/" 2>/dev/null || echo "空"
ls "$TARGET/" 2>/dev/null | tr '\n' ' '
echo ""

# 杀掉之前的测试进程(只传了一个目录)
pkill -f "tar cf -.*a_a1_zh_dialogue" 2>/dev/null || true
sleep 3

echo ""
echo "=== 启动全量tar管道传输 ==="
echo "源: NAS:NAS_VOLUME/科研素材/v42_infinite_dataset/raw/ (5.7TB)"
echo "目标: $TARGET/"
echo ""

# 清理日志
> /var/log/rsync_nas/tar_full.log

# 全量传输: nohup后台运行, 断开SSH不中断
# ServerAlive保持连接不断
nohup bash -c '
    echo "[FULL_START] $(date +%Y-%m-%d\ %H:%M:%S)" >> /var/log/rsync_nas/tar_full.log
    echo "源: NAS raw目录" >> /var/log/rsync_nas/tar_full.log
    echo "目标: DISK_ROOT/v42_dataset_raw/" >> /var/log/rsync_nas/tar_full.log
    
    ssh -o StrictHostKeyChecking=no \
        -o ServerAliveInterval=30 \
        -o ServerAliveCountMax=9999 \
        -o TCPKeepAlive=yes \
        REDACTED_USER@REDACTED_NAS_HOST \
        "cd NAS_VOLUME/科研素材/v42_infinite_dataset && \
         tar cf - \
            --exclude=nas_download_scripts \
            --exclude=\"*.pyc\" \
            --exclude=__pycache__ \
            --exclude=.git \
         raw/" \
    | tar xf - -C DISK_ROOT/v42_dataset_raw/ \
    2>> /var/log/rsync_nas/tar_full.log
    
    EC=$?
    echo "[FULL_END] $(date +%Y-%m-%d\ %H:%M:%S) exit_code=$EC" >> /var/log/rsync_nas/tar_full.log
' > /dev/null 2>&1 &

FULL_PID=$!
echo $FULL_PID > /var/log/rsync_nas/tar_full.pid
echo "全量传输PID: $FULL_PID"

# 等待15秒确认启动
sleep 15

echo ""
echo "=== 状态检查 ==="
if kill -0 $FULL_PID 2>/dev/null; then
    echo "✅ 全量tar传输运行中! PID=$FULL_PID"
    
    # 显示相关进程
    echo ""
    echo "活跃进程:"
    ps aux | grep -E "[t]ar|[s]sh.*REDACTED_USER" | grep -v grep | head -8
    
    echo ""
    echo "目标目录增长:"
    du -sh "$TARGET/" 2>/dev/null
    
    echo ""
    echo "已传输的子目录:"
    du -sh "$TARGET"/*/ 2>/dev/null | sort -rh | head -10
    
    echo ""
    echo "--- 日志 ---"
    cat /var/log/rsync_nas/tar_full.log 2>/dev/null | tail -10
else
    echo "❌ 进程已退出"
    tail -20 /var/log/rsync_nas/tar_full.log 2>/dev/null
fi

echo ""
echo "=== 磁盘空间 ==="
df -h DISK_ROOT | tail -1

echo ""
echo "=== DONE - 传输在后台继续运行 ==="
echo "监控命令: tail -f /var/log/rsync_nas/tar_full.log"
echo "查看大小: du -sh DISK_ROOT/v42_dataset_raw/"
'''

result = subprocess.run(
    ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
     '-o', 'ConnectTimeout=30', 'REDACTED_USER@REDACTED_GPU_HOST', full_cmd],
    capture_output=True, text=True, timeout=120,
    stdin=subprocess.DEVNULL
)

output = result.stdout.strip()
err = result.stderr.strip()
print(f"\n{output}")
if err:
    for l in err.split('\n'):
        if l.strip() and 'warning' not in l.lower() and 'permanently' not in l.lower() and 'host key' not in l.lower():
            print(f"  {l}")
