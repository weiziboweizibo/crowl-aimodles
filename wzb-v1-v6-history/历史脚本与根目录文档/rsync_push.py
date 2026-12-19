import subprocess
import time

print("=" * 65)
print("PUSH模式: 从NAS推送数据到.21的WDC硬盘")
print(time.strftime('%H:%M:%S'))
print("=" * 65)

# 核心思路: SSH到NAS, 从NAS执行rsync PUSH到.21
# 这样NAS端的rsync只处理本地文件系统(无SSH远程路径展开)
push_cmd = r'''
set -e

echo "=== 第1步: .21准备目标目录 ==="
mkdir -p DISK_ROOT/v42_dataset_raw
df -h DISK_ROOT | tail -1

echo ""
echo "=== 第2步: 测试NAS->.21连接 ==="
ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 REDACTED_USER@REDACTED_NAS_HOST \
    "ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 REDACTED_USER@REDACTED_GPU_HOST 'echo PUSH_CONN_OK'" 2>&1

echo ""
echo "=== 第3步: 启动PUSH模式rsync ==="
echo "从NAS执行: rsync raw/ -> REDACTED_USER@REDACTED_GPU_HOST:DISK_ROOT/v42_dataset_raw/"

# 通过SSH到NAS, 在NAS上启动nohup rsync PUSH
ssh -o StrictHostKeyChecking=no -o ConnectTimeout=15 REDACTED_USER@REDACTED_NAS_HOST bash -s << 'PUSHRSYNC'
    set -e
    SOURCE="NAS_VOLUME/科研素材/v42_infinite_dataset/raw"
    TARGET="REDACTED_USER@REDACTED_GPU_HOST:DISK_ROOT/v42_dataset_raw/"
    LOG="NAS_VOLUME/科研素材/v42_infinite_dataset/rsync_push.log"
    
    # 清理旧日志
    > "$LOG"
    
    # 杀掉旧的rsync
    pkill -f "rsync.*REDACTED_GPU_HOST" 2>/dev/null || true
    sleep 2
    
    echo "源: $SOURCE ($(du -sh "$SOURCE" 2>/dev/null | cut -f1))"
    echo "目标: $TARGET"
    echo "日志: $LOG"
    
    # PUSH模式rsync: NAS主动推送到.21
    # 关键: 本地路径不需要SSH远程展开, 避免中文编码问题
    nohup rsync -avz --progress --partial --timeout=600 \
        --exclude='*.pyc' \
        --exclude='__pycache__' \
        --exclude='.git' \
        --exclude='nas_download_scripts/' \
        -e 'ssh -o StrictHostKeyChecking=no -o ConnectTimeout=15' \
        "$SOURCE/" \
        "$TARGET" \
        > "$LOG" 2>&1 &
    
    PID=$!
    echo $PID > NAS_VOLUME/科研素材/v42_infinite_dataset/rsync_push.pid
    echo "NAS端PID: $PID"
    
    sleep 15
    
    echo ""
    echo "=== NAS端状态检查 ==="
    if kill -0 $PID 2>/dev/null; then
        echo "✅ rsync PUSH运行中! PID=$PID"
        ps aux | grep "[r]sync" | grep -v grep
        echo ""
        echo "--- 日志(最后30行) ---"
        tail -30 "$LOG" 2>/dev/null
    else
        echo "❌ rsync已退出"
        cat "$LOG" 2>/dev/null | head -40
    fi
PUSHRSYNC

echo ""
echo "=== 第4步: 检查.21端接收状态 ==="
sleep 5
du -sh DISK_ROOT/v42_dataset_raw/ 2>/dev/null || echo "目录为空或不存在"
df -h DISK_ROOT | tail -1

echo ""
echo "=== DONE ==="
'''

result = subprocess.run(
    ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
     '-o', 'ConnectTimeout=90', 'REDACTED_USER@REDACTED_GPU_HOST', push_cmd],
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
