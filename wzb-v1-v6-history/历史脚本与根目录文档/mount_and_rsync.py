import subprocess
import time

print("=" * 65)
print("步骤2: 挂载WDC硬盘 + 启动rsync从NAS复制数据集")
print(time.strftime('%H:%M:%S'))
print("=" * 65)

# 完整的挂载+复制脚本，通过ssh在10.21上执行
# 使用nohup后台运行rsync，这样即使SSH断开也能继续

setup_and_rsync_cmd = r'''
set -e

# 1. 检查ntfs-3g是否可用
if ! which ntfs-3g >/dev/null 2>&1 && ! modprobe ntfs3g 2>/dev/null; then
    echo "尝试安装ntfs-3g..."
    yum install -y ntfs-3g 2>/dev/null || apt-get install -y ntfs-3g 2>/dev/null || true
fi

# 2. 创建挂载点
mkdir -p DISK_ROOT

# 3. 尝试挂载NTFS分区
if mount | grep -q "DISK_ROOT"; then
    echo "已挂载"
else
    # 尝试ntfs-3g挂载
    if which ntfs-3g >/dev/null 2>&1; then
        ntfs-3g /dev/sda1 DISK_ROOT -o force 2>/dev/null || mount -t ntfs-3g /dev/sda1 DISK_ROOT 2>/dev/null || \
        mount -t ntfs3g /dev/sda1 DISK_ROOT 2>/dev/null || true
    fi
    
    # 如果ntfs挂载失败，用通用mount
    if ! mount | grep -q "DISK_ROOT"; then
        mount /dev/sda1 DISK_ROOT 2>/dev/null || true
    fi
fi

# 确认挂载成功
echo "=== 挂载结果 ==="
mount | grep wdc_disk || echo "挂载可能失败，检查:"
lsblk /dev/sda1
df -hT | grep sda || true

# 4. 创建目标目录
TARGET="DISK_ROOT/v42_infinite_dataset/raw"
mkdir -p "$TARGET"

# 5. 显示源数据大小(从NAS)
echo "=== NAS源数据概况 ==="
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/ 2>/dev/null || echo "无法访问NAS路径(这是正常的，将在rsync中通过SSH远程执行)"

echo ""
echo "=== 目标磁盘空间 ==="
df -h DISK_ROOT

# 6. 启动rsync (后台运行)
echo ""
echo "=== 启动rsync ==="

# 先生成日志目录
mkdir -p /var/log/rsync_nas

# 用nohup启动rsync，通过SSH从NAS拉取数据
# 使用archive模式保持权限、时间戳等
# --progress 显示进度
# --partial 支持断点续传
# -z 压缩传输

nohup rsync -avz --progress --partial \
    --timeout=600 \
    --exclude='*.pyc' \
    --exclude='__pycache__' \
    --exclude='.git' \
    -e 'ssh -o StrictHostKeyChecking=no -o ConnectTimeout=15' \
    REDACTED_USER@REDACTED_NAS_HOST:NAS_VOLUME/科研素材/v42_infinite_dataset/raw/ \
    "$TARGET/" \
    > /var/log/rsync_nas/progress.log 2>&1 &

RSYNC_PID=$!
echo "rsync PID: $RSYNC_PID"
echo $RSYNC_PID > /var/log/rsync_nas/rsync.pid

echo ""
echo "rs已在后台启动!"
echo "日志: /var/log/rsync_nas/progress.log"
echo "PID文件: /var/log/rsync_nas/rsync.pid"
echo "=== SETUP_DONE ==="
'''

result = subprocess.run(
    ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
     '-o', 'ConnectTimeout=20', 'REDACTED_USER@REDACTED_GPU_HOST', setup_and_rsync_cmd],
    capture_output=True, text=True, timeout=60,
    stdin=subprocess.DEVNULL
)

output = result.stdout.strip()
err = result.stderr.strip()

print(f"\n{output}")
if err:
    for l in err.split('\n'):
        if 'head' not in l and 'warning' not in l.lower() and 'permanently' not in l.lower() and l.strip():
            print(f"  {l}")

# 等几秒后检查rsync是否真的启动了
time.sleep(8)

check_cmd = '''
echo "=== RSYNC STATUS ===";
if [ -f /var/log/rsync_nas/rsync.pid ]; then
    PID=$(cat /var/log/rsync_nas/rsync.pid);
    if kill -0 $PID 2>/dev/null; then
        echo "rsync 运行中! PID=$PID";
        ps aux | grep $PID | grep -v grep;
        echo "--- 最近日志 ---";
        tail -10 /var/log/rsync_nas/progress.log 2>/dev/null;
        echo "--- 目标空间 ---";
        df -h DISK_ROOT;
    else
        echo "rsync 进程不存在!";
        tail -20 /var/log/rsync_nas/progress.log 2>/dev/null;
    fi
else
    echo "PID文件不存在!";
    tail -10 /var/log/rsync_nas/progress.log 2>/dev/null;
fi
echo "=== CHECK_DONE ==="
'''

result2 = subprocess.run(
    ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
     '-o', 'ConnectTimeout=15', 'REDACTED_USER@REDACTED_GPU_HOST', check_cmd],
    capture_output=True, text=True, timeout=30,
    stdin=subprocess.DEVNULL
)

out2 = result2.stdout.strip()
err2 = result2.stderr.strip()
print(f"\n{out2}")
if err2:
    for l in err2.split('\n'):
        if 'head' not in l and 'warning' not in l.lower() and l.strip():
            print(f"  {l}")
