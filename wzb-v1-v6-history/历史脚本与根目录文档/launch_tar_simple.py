import subprocess
import time

print("=" * 60)
print("启动全量传输 (简洁版)", time.strftime('%H:%M:%S'))

cmd = r'''
mountpoint -q DISK_ROOT || mount /dev/sda1 DISK_ROOT 2>/dev/null || true
mkdir -p DISK_ROOT/v42_dataset_raw /var/log/rsync_nas
> /var/log/rsync_nas/tar_full.log

echo "启动nohup全量tar传输..."
nohup bash -c 'ssh -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -o ServerAliveCountMax=9999 REDACTED_USER@REDACTED_NAS_HOST "cd NAS_VOLUME/科研素材/v42_infinite_dataset && tar cf --exclude=nas_download_scripts --exclude=\"*.pyc\" --exclude=__pycache__ --exclude=.git - raw/" | tar xf - -C DISK_ROOT/v42_dataset_raw/; echo DONE_$(date) >> /var/log/rsync_nas/tar_full.log' > /dev/null 2>&1 &
echo $! > /var/log/rsync_nas/tar_full.pid
echo "PID: $(cat /var/log/rsync_nas/tar_full.pid)"
sleep 5
kill -0 $(cat /var/log/rsync_nas/tar_full.pid) 2>/dev/null && echo "RUNNING" || echo "DIED"
du -sh DISK_ROOT/v42_dataset_raw/
df -h DISK_ROOT | tail -1
'''

r = subprocess.run(
    ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
     '-o', 'ConnectTimeout=15', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
    capture_output=True, text=True, timeout=30,
    stdin=subprocess.DEVNULL
)
print(r.stdout.strip())
if r.stderr.strip():
    for l in r.stderr.split('\n'):
        if l.strip() and 'warning' not in l.lower() and 'permanently' not in l.lower():
            print(f"  {l}")
