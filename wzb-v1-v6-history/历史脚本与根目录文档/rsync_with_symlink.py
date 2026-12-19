import subprocess
import time

print("=" * 65)
print("修复方案: NAS创建英文符号链接 + 直接root运行rsync")
print(time.strftime('%H:%M:%S'))
print("=" * 65)

fix_cmd = r'''
set -e

# ===== 第1步: 确认挂载 =====
if ! mountpoint -q DISK_ROOT; then
    mount /dev/sda1 DISK_ROOT 2>/dev/null || ntfs-3g /dev/sda1 DISK_ROOT -o force 2>/dev/null || true
fi
echo "=== 挂载状态 ==="
df -h DISK_ROOT | tail -1

# ===== 第2步: 在NAS上创建英文符号链接 =====
echo ""
echo "=== 在NAS创建英文符号链接 ==="
ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 REDACTED_USER@REDACTED_NAS_HOST bash -s << 'NASLINK'
    # 检查符号链接是否已存在
    if [ -L NAS_VOLUME/v42_data ]; then
        echo "符号链接已存在: NAS_VOLUME/v42_data"
        ls -la NAS_VOLUME/v42_data
    else
        ln -s NAS_VOLUME/科研素材/v42_infinite_dataset NAS_VOLUME/v42_data
        echo "✅ 创建符号链接: NAS_VOLUME/v42_data -> NAS_VOLUME/科研素材/v42_infinite_dataset"
        ls -la NAS_VOLUME/v42_data
    fi
    # 验证raw目录可访问
    echo ""
    echo "raw目录大小:"
    du -sh NAS_VOLUME/v42_data/raw/ 2>/dev/null || echo "无法访问"
NASLINK

# ===== 第3步: 清理旧日志和进程 =====
mkdir -p /var/log/rsync_nas
> /var/log/rsync_nas/progress.log
# 杀掉旧的rsync进程
pkill -f "rsync.*REDACTED_USER@REDACTED_NAS_HOST" 2>/dev/null || true
sleep 2

# ===== 第4步: 启动rsync (使用英文符号链接路径) =====
TARGET="DISK_ROOT/v42_dataset_raw"
mkdir -p "$TARGET"

echo ""
echo "=== 启动rsync ==="
echo "源: REDACTED_USER@REDACTED_NAS_HOST:NAS_VOLUME/v42_data/raw/"
echo "目标: $TARGET/"

# 直接以当前root身份运行rsync (不用sudo)
nohup rsync -avz --progress --partial --timeout=600 \
    --exclude='*.pyc' \
    --exclude='__pycache__' \
    --exclude='.git' \
    --exclude='nas_download_scripts/' \
    --chmod=Dugo=rX \
    -e 'ssh -o StrictHostKeyChecking=no -o ConnectTimeout=15' \
    REDACTED_USER@REDACTED_NAS_HOST:NAS_VOLUME/v42_data/raw/ \
    "$TARGET/" \
    > /var/log/rsync_nas/progress.log 2>&1 &

PID=$!
echo $PID > /var/log/rsync_nas/rsync.pid
echo "PID: $PID"

# 等待启动并检查状态
sleep 15

echo ""
echo "=== 状态检查 ==="
if kill -0 $PID 2>/dev/null; then
    echo "✅ rsync运行中! PID=$PID"
    ps aux | grep "[r]sync" | grep -v grep
    echo ""
    echo "--- 日志(最后30行) ---"
    tail -30 /var/log/rsync_nas/progress.log 2>/dev/null
else
    echo "❌ rsync已退出, 完整日志:"
    cat /var/log/rsync_nas/progress.log 2>/dev/null | head -50
fi
echo "=== DONE ==="
'''

result = subprocess.run(
    ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
     '-o', 'ConnectTimeout=60', 'REDACTED_USER@REDACTED_GPU_HOST', fix_cmd],
    capture_output=True, text=True, timeout=180,
    stdin=subprocess.DEVNULL
)

output = result.stdout.strip()
err = result.stderr.strip()
print(f"\n{output}")
for l in err.split('\n'):
    if 'head' not in l and 'warning' not in l.lower() and 'permanently' not in l.lower() and 'host key' not in l.lower() and l.strip():
        print(f"  {l}")
