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

cmd = f'''set -e
mkdir -p /var/log/rsync_nas
TARGET="{TARGET}"
pkill -9 -f "tar " 2>/dev/null; pkill -9 -f "ssh.*REDACTED_USER" 2>/dev/null; sleep 2
COUNT=0
for D in {DL}; do
    COUNT=$((COUNT+1))
    SZ=$(du -sb "$TARGET/$D/" 2>/dev/null|cut -f1)
    if [ -n "$SZ" ] && [ "$SZ" -gt 524288000 ]; then
        echo "[$COUNT/{N}] SKIP $D"
        continue
    fi
    echo "[$COUNT/{N}] START $D $(date +%H:%M:%S)"
    nohup bash -c "ssh -o StrictHostKeyChecking=no -o ServerAliveInterval=15 -o ServerAliveCountMax=9999 -o Compression=no REDACTED_USER@REDACTED_NAS_HOST \\"cd NAS_VOLUME/科研素材/v42_infinite_dataset/raw && tar cf - $D\\" | tar xf - -C $TARGET/; echo DONE_$D >> /var/log/rsync_nas/speed.log" > /dev/null 2>&1 &
    sleep 0.5
done
echo LAUNCHED
sleep 8
ps aux | grep "[t]ar xf" | grep -v grep | wc -l
du -sh $TARGET/
df -h MOUNT_ROOT/新加卷 | tail -1'''

r = subprocess.run(
    ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
     '-o', 'ConnectTimeout=60', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
    capture_output=True, text=True, timeout=120,
    stdin=subprocess.DEVNULL
)
print(r.stdout.strip())
