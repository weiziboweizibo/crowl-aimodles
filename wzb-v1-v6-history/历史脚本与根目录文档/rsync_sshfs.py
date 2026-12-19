import subprocess
import time

print("=" * 65)
print("方案C: sshfs挂载NAS + 本地复制")
print(time.strftime('%H:%M:%S'))
print("=" * 65)

sshfs_cmd = r'''
set -e

echo "=== 第1步: 检查/安装sshfs ==="
which sshfs 2>/dev/null || {
    echo "安装sshfs..."
    yum install -y fuse-sshfs 2>/dev/null || dnf install -y fuse-sshfs 2>/dev/null || {
        echo "yum/dnf失败, 尝试EPEL..."
        yum install -y epel-release 2>/dev/null || true
        yum install -y fuse-sshfs 2>/dev/null || dnf install -y fuse-sshfs 2>/dev/null
    }
}
which sshfs && echo "✅ sshfs可用: $(which sshfs)" || echo "❌ sshfs安装失败"

echo ""
echo "=== 第2步: 创建挂载点 ==="
mkdir -p MOUNT_ROOT/nas_raw
df -h DISK_ROOT | tail -1

echo ""
echo "=== 第3步: sshfs挂载NAS raw目录 ==="
# 先清理旧挂载
umount MOUNT_ROOT/nas_raw 2>/dev/null || true
sleep 1

# 挂载NAS的raw目录 (使用英文符号链接路径避免编码问题)
sshfs -o IdentityFile=/REDACTED_HOME/.ssh/id_rsa \
      -o StrictHostKeyChecking=no \
      -o ConnectTimeout=15 \
      -o allow_other \
      -o readdir_inplace \
      REDACTED_USER@REDACTED_NAS_HOST:NAS_VOLUME/科研素材/v42_data_link/raw \
      MOUNT_ROOT/nas_raw 2>&1

if [ $? -eq 0 ]; then
    echo "✅ sshfs挂载成功!"
else
    echo "❌ sshfs挂载失败, 尝试reconnect..."
    sshfs -o IdentityFile=/REDACTED_HOME/.ssh/id_rsa \
          -o StrictHostKeyChecking=no \
          -o ConnectTimeout=15 \
          -o allow_other \
          -o reconnect \
          REDACTED_USER@REDACTED_NAS_HOST:NAS_VOLUME/科研素材/v42_data_link/raw \
          MOUNT_ROOT/nas_raw 2>&1
fi

echo ""
echo "=== 验证挂载 ==="
mount | grep nas_raw
ls MOUNT_ROOT/nas_raw/ 2>&1 | head -20
du -sh MOUNT_ROOT/nas_raw/ 2>/dev/null

echo ""
echo "=== 第4步: 启动本地复制 (cp/rsync) ==="
TARGET="DISK_ROOT/v42_dataset_raw"
mkdir -p "$TARGET"

# 使用nohup后台运行复制
nohup rsync -avz --progress --partial --timeout=600 \
    --exclude='*.pyc' \
    --exclude='__pycache__' \
    --exclude='.git' \
    --exclude='nas_download_scripts/' \
    MOUNT_ROOT/nas_raw/ \
    "$TARGET/" \
    > /var/log/rsync_nas/progress.log 2>&1 &

PID=$!
echo $PID > /var/log/rsync_nas/rsync.pid
echo "复制PID: $PID"

sleep 20

echo ""
echo "=== 状态检查 ==="
if kill -0 $PID 2>/dev/null; then
    echo "✅ 复制运行中! PID=$PID"
    ps aux | grep "[r]sync" | grep -v grep
    echo ""
    du -sh "$TARGET/" 2>/dev/null
    echo ""
    tail -20 /var/log/rsync_nas/progress.log 2>/dev/null
else
    echo "❌ 进程已退出"
    tail -30 /var/log/rsync_nas/progress.log 2>/dev/null
fi
echo "=== DONE ==="
'''

result = subprocess.run(
    ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
     '-o', 'ConnectTimeout=120', 'REDACTED_USER@REDACTED_GPU_HOST', sshfs_cmd],
    capture_output=True, text=True, timeout=240,
    stdin=subprocess.DEVNULL
)

output = result.stdout.strip()
err = result.stderr.strip()
print(f"\n{output}")
if err:
    for l in err.split('\n'):
        if l.strip() and 'warning' not in l.lower() and 'permanently' not in l.lower() and 'host key' not in l.lower():
            print(f"  {l}")
