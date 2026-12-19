import subprocess
import time

print("=" * 65)
print("修复rsync: 切换root + 英文路径")
print(time.strftime('%H:%M:%S'))
print("=" * 65)

fix_cmd = r'''
set -e

# 确认挂载
if ! mountpoint -q DISK_ROOT; then
    mount /dev/sda1 DISK_ROOT 2>/dev/null || ntfs-3g /dev/sda1 DISK_ROOT -o force 2>/dev/null || true
fi
echo "挂载OK"
df -h DISK_ROOT | tail -1

# 清理旧日志
> /var/log/rsync_nas/progress.log

# 目标路径改用纯英文 (避免NTFS中文兼容问题)
TARGET="DISK_ROOT/v42_dataset_raw"
mkdir -p "$TARGET"

# 用sudo -E 或直接以root身份运行rsync
# 先测试root SSH连接
ssh -T -o StrictHostKeyChecking=no -o ConnectTimeout=10 REDACTED_USER@REDACTED_NAS_HOST "echo ROOT_OK" 2>&1 | head -1

echo "启动rsync (root模式, 英文路径)..."

# 方法: 通过sudo -E 运行rsync，保留环境变量让SSH密钥生效
nohup sudo -E rsync -avz --progress --partial --timeout=600 \
    --exclude='*.pyc' \
    --exclude='__pycache__' \
    --exclude='.git' \
    --chmod=Dugo=rX \
    -e 'ssh -o StrictHostKeyChecking=no -o ConnectTimeout=15' \
    REDACTED_USER@REDACTED_NAS_HOST:NAS_VOLUME/科研素材/v42_infinite_dataset/raw/ \
    "$TARGET/" \
    > /var/log/rsync_nas/progress.log 2>&1 &

PID=$!
echo $PID > /var/log/rsync_nas/rsync.pid
echo "PID: $PID"

sleep 8

echo ""
echo "=== 状态检查 ===";
if kill -0 $PID 2>/dev/null; then
    echo "✅ rsync运行中! PID=$PID";
    ps aux | grep "[r]sync" | grep -v grep;
    echo "";
    echo "--- 日志(最后20行) ---";
    tail -20 /var/log/rsync_nas/progress.log 2>/dev/null;
else
    echo "--- 完整日志 ---";
    cat /var/log/rsync_nas/progress.log 2>/dev/null | head -30;
fi
echo "=== DONE ==="
'''

result = subprocess.run(
    ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
     '-o', 'ConnectTimeout=30', 'REDACTED_USER@REDACTED_GPU_HOST', fix_cmd],
    capture_output=True, text=True, timeout=120,
    stdin=subprocess.DEVNULL
)

output = result.stdout.strip()
err = result.stderr.strip()
print(f"\n{output}")
for l in err.split('\n'):
    if 'head' not in l and 'warning' not in l.lower() and 'permanently' not in l.lower() and 'host key' not in l.lower() and l.strip():
        print(f"  {l}")
