import subprocess

def ssh21(cmd, timeout=20):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip()

dirs_out = ssh21('ssh -o StrictHostKeyChecking=no -o ConnectTimeout=8 REDACTED_USER@REDACTED_NAS_HOST "ls -1 NAS_VOLUME/科研素材/v42_infinite_dataset/raw/"')
dir_list = [d for d in dirs_out.split('\n') if d.strip()]
N = len(dir_list)
DL = ' '.join(dir_list)
TARGET = "MOUNT_ROOT/新加卷/v42_dataset_raw"

print(f"全量续传: {N}个目录 -> {TARGET}")

cmd = f'''set -e
mkdir -p /var/log/rsync_nas > /var/log/rsync_nas/resume.log
TARGET="{TARGET}"

echo "=== 停旧进程 ==="
pkill -9 -f "tar " 2>/dev/null; pkill -9 -f "ssh.*REDACTED_USER" 2>/dev/null
sleep 2

echo "=== 全量续传启动 $(date) ==="
echo "目标: $TARGET"
COUNT=0
for D in {DL}; do
    COUNT=$((COUNT+1))
    CUR=$(du -sh "$TARGET/$D/" 2>/dev/null|cut -f1)
    echo "[$COUNT/{N}] START $D (已有 $CUR) $(date +%H:%M:%S)"
    nohup bash -c "ssh -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -o ServerAliveCountMax=9999 REDACTED_USER@REDACTED_NAS_HOST \\"cd NAS_VOLUME/科研素材/v42_infinite_dataset/raw && tar cf - $D\\" | tar xf - -C $TARGET/; echo DONE_$D_$(date +%H:%M:%S) >> /var/log/rsync_nas/resume.log" > /dev/null 2>&1 &
    echo "  PID=$!"
    sleep 1
done

echo ""
echo "=== ALL LAUNCHED $(date) ==="
sleep 8
echo "--- 活跃tar进程 ---"
ps aux | grep "[t]ar xf" | grep -v grep | wc | awk "{print \"  个解压进程\"}"
ps aux | grep "[t]ar cf" | grep -v grep | wc | awk "{print \"  个打包进程\"}"
echo "--- 数据量 ---"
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
        if l.strip() and 'warning' not in l.lower() and 'permanently' not in l.lower():
            print(f"  {l}")
