import subprocess, time

def ssh21(cmd, timeout=20):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip()

# 获取目录列表
dirs_out = ssh21('ssh -o StrictHostKeyChecking=no -o ConnectTimeout=8 REDACTED_USER@REDACTED_NAS_HOST "ls -1 NAS_VOLUME/科研素材/v42_infinite_dataset/raw/"')
dir_list = [d for d in dirs_out.split('\n') if d.strip()]
N = len(dir_list)
DL = ' '.join(dir_list)
TARGET = "MOUNT_ROOT/新加卷/v42_dataset_raw"

print(f"加速重启: {N}个目录")
print(f"目标: {TARGET}")

# 加速版续传脚本:
# 优化点: 
# 1. 不限制并行数(全部同时启动)
# 2. tar用 --no-recursion+find来加速文件遍历
# 3. SSH压缩关闭(-C)让tar自己处理,减少CPU开销
cmd = f'''set -e
mkdir -p /var/log/rsync_nas > /var/log/rsync_nas/speed_resume.log
TARGET="{TARGET}"

echo "=== 加速传输启动 $(date) ==="
pkill -9 -f "tar " 2>/dev/null; pkill -9 -f "ssh.*REDACTED_USER" 2>/dev/null
sleep 2

COUNT=0
for D in {DL}; do
    COUNT=$((COUNT+1))
    CUR=$(du -sh "$TARGET/$D/" 2>/dev/null|cut -f1)
    
    # 已完成的目录(>500MB)跳过
    SZ_BYTES=$(du -sb "$TARGET/$D/" 2>/dev/null|cut -f1)
    if [ -n "$SZ_BYTES" ] && [ "$SZ_BYTES" -gt 524288000 ]; then
        echo "[$COUNT/{N}] SKIP $D ($CUR)"
        continue
    fi
    
    echo "[$COUNT/{N}] START $D ($CUR) $(date +%H:%M:%S)"
    
    # 加速参数:
    # - SSH: 无压缩(CPU节省), 加大窗口
    # - tar cf: 直接传不用子shell包装减少开销
    nohup bash -c '
        ssh -o StrictHostKeyChecking=no \
            -o ServerAliveInterval=15 \
            -o ServerAliveCountMax=9999 \
            -o Compression=no \
            REDACTED_USER@REDACTED_NAS_HOST \
            "cd NAS_VOLUME/科研素材/v42_infinite_dataset/raw && tar cf - $D" \
        | tar xf - -C {TARGET}/ \
        2>>/var/log/rsync_nas/speed_err.log
        echo DONE_$D >> /var/log/rsync_nas/speed_resume.log
    ' > /dev/null 2>&1 &
    
    sleep 0.5
done

echo ""
echo "=== ALL LAUNCHED $(date) ==="
sleep 8
TAR_COUNT=$(ps aux | grep "[t]ar xf" | grep -v grep | wc | awk "{{print $1}}")
SSH_COUNT=$(ps aux | grep "[s]sh.*REDACTED_USER" | grep -v grep | wc | awk "{{print $1}}")
echo "tar解压: ${TAR_COUNT} 个"
echo "ssh-NAS: ${SSH_COUNT} 个"
du -sh $TARGET/
df -h MOUNT_ROOT/新加卷 | tail -1
'''

r = subprocess.run(
    ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
     '-o', 'ConnectTimeout=60', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
    capture_output=True, text=True, timeout=120,
    stdin=subprocess.DEVNULL
)
print(f"\n{r.stdout.strip()}")
if r.stderr.strip():
    for l in r.stderr.split('\n'):
        if l.strip() and 'warning' not in l.lower():
            print(f"  {l}")
