import subprocess
import time

def ssh21(cmd, timeout=20):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip()

print("获取子目录列表...")
dirs = ssh21(r'''ssh -o StrictHostKeyChecking=no REDACTED_USER@REDACTED_NAS_HOST "ls -1 NAS_VOLUME/科研素材/v42_infinite_dataset/raw/"''')
dir_list = [d for d in dirs.split('\n') if d.strip()]
print(f"共 {len(dir_list)} 个: {', '.join(dir_list)}")

print("\n清理旧进程...")
ssh21("pkill -f 'tar cf.*raw/' 2>/dev/null; sleep 1")

N = len(dir_list)
DL = ' '.join(dir_list)

cmd = f'''
set -e
mkdir -p /var/log/rsync_nas DISK_ROOT/v42_dataset_raw
> /var/log/rsync_nas/per_dir.log
TARGET=DISK_ROOT/v42_dataset_raw
COUNT=0
for D in {DL}; do
    COUNT=$((COUNT+1))
    if [ -d "$TARGET/$D" ]; then
        echo "[$COUNT/{N}] SKIP $D ($(du -sh $TARGET/$D 2>/dev/null|cut -f1))" >> /var/log/rsync_nas/per_dir.log
        continue
    fi
    echo "[$COUNT/{N}] START $D $(date +%H:%M:%S)" >> /var/log/rsync_nas/per_dir.log
    nohup bash -c "ssh -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -o ServerAliveCountMax=9999 REDACTED_USER@REDACTED_NAS_HOST \\"cd NAS_VOLUME/科研素材/v42_infinite_dataset/raw && tar cf - $D\\" | tar xf - -C $TARGET/; echo DONE_$D_$(date) >> /var/log/rsync_nas/per_dir.log" > /dev/null 2>&1 &
    echo "  PID=$!" >> /var/log/rsync_nas/per_dir.log
    sleep 1
done
echo "=== LAUNCHED ==="
sleep 5
echo "--- 活跃tar进程 ---"
ps aux | grep "[t]ar" | grep -v grep | head -15
echo "--- 目标目录 ---"
du -sh $TARGET/
ls $TARGET/ 2>/dev/null | tr "\\n" " "
echo ""
df -h DISK_ROOT | tail -1
cat /var/log/rsync_nas/per_dir.log
'''

r = subprocess.run(
    ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
     '-o', 'ConnectTimeout=30', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
    capture_output=True, text=True, timeout=90,
    stdin=subprocess.DEVNULL
)

print(r.stdout.strip())
if r.stderr.strip():
    for l in r.stderr.split('\n'):
        if l.strip() and 'warning' not in l.lower():
            print(f"  {l}")
