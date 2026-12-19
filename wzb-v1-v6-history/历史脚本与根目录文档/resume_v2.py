import subprocess

def ssh21(cmd, timeout=20):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip()

# 获取NAS目录列表
dirs_out = ssh21('ssh -o StrictHostKeyChecking=no -o ConnectTimeout=8 REDACTED_USER@REDACTED_NAS_HOST "ls -1 NAS_VOLUME/科研素材/v42_infinite_dataset/raw/"')
dir_list = [d for d in dirs_out.split('\n') if d.strip()]
N = len(dir_list)
DL = ' '.join(dir_list)
TARGET = "MOUNT_ROOT/新加卷/v42_dataset_raw"

print(f"目录数: {N}, 目标: {TARGET}")

cmd = f'''set -e
mkdir -p /var/log/rsync_nas > /var/log/rsync_nas/resume.log
TARGET="{TARGET}"
COUNT=0
for D in {DL}; do
    COUNT=$((COUNT+1))
    SZ=$(du -sb "$TARGET/$D/" 2>/dev/null|cut -f1)
    if [ -n "$SZ" ] && [ "$SZ" -gt 10485760 ]; then
        SH=$(du -sh "$TARGET/$D/" 2>/dev/null|cut -f1)
        echo "[$COUNT/{N}] SKIP $D ($SH)"
        continue
    fi
    echo "[$COUNT/{N}] START $D $(date +%H:%M:%S)"
    nohup bash -c "ssh -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -o ServerAliveCountMax=9999 REDACTED_USER@REDACTED_NAS_HOST \\"cd NAS_VOLUME/科研素材/v42_infinite_dataset/raw && tar cf - $D\\" | tar xf - -C $TARGET/; echo DONE_$D_$(date) >> /var/log/rsync_nas/resume.log" > /dev/null 2>&1 &
    echo "  PID=$!"
    sleep 1
done
echo "=== LAUNCHED ==="
sleep 5
ps aux | grep "[t]ar" | grep -v grep | head -15
du -sh $TARGET/
df -h MOUNT_ROOT/新加卷 | tail -1
cat /var/log/rsync_nas/resume_log'''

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
