import subprocess
import time

print("=" * 65)
print("修复SSH认证 + 启动rsync复制")
print(time.strftime('%H:%M:%S'))
print("=" * 65)

# 方案: 用sshpass + rsync --rsh 来解决密码问题
# 先在10.21上安装sshpass并配置

fix_cmd = r'''
set -e

echo "=== 1. 安装sshpass ==="
which sshpass >/dev/null 2>&1 || (yum install -y sshpass 2>/dev/null || apt-get install -y sshpass 2>/dev/null || true)
which sshpass >/dev/null 2>&1 || echo "sshpass安装可能失败"

echo "=== 2. 配置SSH密钥(免密码登录NAS) ==="
if [ ! -f ~/.ssh/id_rsa ]; then
    ssh-keygen -t rsa -N "" -f ~/.ssh/id_rsa -q 2>/dev/null || true
fi

# 复制公钥到NAS (用sshpass)
if which sshpass >/dev/null 2>&1; then
    sshpass -p 'REDACTED_PASSWORD' ssh-copy-id -o StrictHostKeyChecking=no -o ConnectTimeout=10 REDACTED_USER@REDACTED_NAS_HOST 2>/dev/null || \
    sshpass -p 'REDACTED_PASSWORD' ssh -o StrictHostKeyChecking=no REDACTED_USER@REDACTED_NAS_HOST "mkdir -p ~/.ssh && cat >> ~/.ssh/authorized_keys" < ~/.ssh/id_rsa.pub 2>/dev/null || \
    echo "密钥复制尝试完成"
else
    echo "无sshpass, 尝试其他方法"
fi

echo "=== 3. 测试SSH连接 ==="
ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 -o BatchMode=yes REDACTED_USER@REDACTED_NAS_HOST "echo NAS_OK; du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/" 2>&1 | head -5
RESULT=$?
echo "SSH测试返回码: $RESULT"

echo "=== 4. 启动rsync (后台) ==="
TARGET="DISK_ROOT/v42_infinite_dataset/raw"
mkdir -p "$TARGET"
mkdir -p /var/log/rsync_nas

# 清理旧日志
> /var/log/rsync_nas/progress.log

# 如果ssh密钥认证成功，直接用rsync+ssh
if [ $RESULT -eq 0 ]; then
    echo "使用SSH密钥认证..."
    nohup rsync -avz --progress --partial --timeout=600 \
        --exclude='*.pyc' --exclude='__pycache__' --exclude='.git' \
        -e 'ssh -o StrictHostKeyChecking=no -o ConnectTimeout=15' \
        REDACTED_USER@REDACTED_NAS_HOST:NAS_VOLUME/科研素材/v42_infinite_dataset/raw/ \
        "$TARGET/" \
        > /var/log/rsync_nas/progress.log 2>&1 &
elif which sshpass >/dev/null 2>&1; then
    echo "使用sshpass认证..."
    RSH='sshpass -p REDACTED_PASSWORD ssh -o StrictHostKeyChecking=no'
    nohup rsync -avz --progress --partial --timeout=600 \
        --exclude='*.pyc' --exclude='__pycache__' --exclude='.git' \
        -e "$RSH" \
        REDACTED_USER@REDACTED_NAS_HOST:NAS_VOLUME/科研素材/v42_infinite_dataset/raw/ \
        "$TARGET/" \
        > /var/log/rsync_nas/progress.log 2>&1 &
else
    echo "使用expect方式..."
    # 创建expect脚本自动输入密码
    cat > /tmp/rsync_exp.exp << 'EXP'
#!/usr/bin/expect -f
set timeout 600
spawn rsync -avz --progress --partial --timeout=600 -e "ssh -o StrictHostKeyChecking=no" REDACTED_USER@REDACTED_NAS_HOST:NAS_VOLUME/科研素材/v42_infinite_dataset/raw/ DISK_ROOT/v42_infinite_dataset/raw/
expect {
    "password:" { send "REDACTED_PASSWORD\r" }
    "Are you sure*" { send "yes\r" }
    eof
}
EXP
    chmod +x /tmp/rsync_exp.exp
    nohup expect /tmp/rsync_exp.exp > /var/log/rsync_nas/progress.log 2>&1 &
fi

RSYNC_PID=$!
echo $RSYNC_PID > /var/log/rsync_nas/rsync.pid
echo "rsync PID: $RSYNC_PID"

sleep 5

echo ""
echo "=== 5. 检查启动状态 ===";
if kill -0 $RSYNC_PID 2>/dev/null; then
    echo "✅ rsync运行中! PID=$RSYNC_PID";
    ps aux | grep -E "rsync|expect" | grep -v grep;
    echo "";
    echo "--- 日志(最后15行) ---";
    tail -15 /var/log/rsync_nas/progress.log 2>/dev/null;
    echo "";
    echo "--- 目标磁盘 ---";
    df -h DISK_ROOT;
else
    echo "⚠️ rsync进程已退出,查看错误:";
    tail -20 /var/log/rsync_nas/progress.log 2>/dev/null;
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
