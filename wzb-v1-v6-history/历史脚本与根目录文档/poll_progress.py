import subprocess
import time

def monitor():
    cmd = r'''
PID=$(cat /var/log/rsync_nas/tar_full.pid 2>/dev/null)
ALIVE="dead"
[ -n "$PID" ] && kill -0 $PID 2>/dev/null && ALIVE="alive"
SIZE=$(du -s DISK_ROOT/v42_dataset_raw/ 2>/dev/null | cut -f1)
DISK=$(df DISK_ROOT | tail -1 | awk '{print $4}')
COUNT=$(ls -d MOUNT_ROOT/wwdc_disk/v42_dataset_raw/*/ 2>/dev/null | wc -l)
echo "PID=$PID STATUS=$ALIVE SIZE_KB=$SIZE DISK_FREE_KB=$Disk DIRS=$COUNT"
du -sh DISK_ROOT/v42_dataset_raw/*/ 2>/dev/null | sort -rh | head -10
'''
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST',
         r'''echo "=== $(date +%H:%M:%S) ===" && PID=$(cat /var/log/rsync_nas/tar_full.pid 2>/dev/null) && ([ -n "$PID" ] && kill -0 $PID 2>/dev/null && echo "✅ RUNNING PID=$PID" || echo "❌ STOPPED") && echo "---数据量---" && du -sh DISK_ROOT/v42_dataset_raw/ && echo "---子目录(前10)---" && du -sh DISK_ROOT/v42_dataset_raw/*/ 2>/dev/null | sort -rh | head -10 && echo "---磁盘---" && df -h DISK_ROOT | tail -1'''],
        capture_output=True, text=True, timeout=20,
        stdin=subprocess.DEVNULL
    )
    print(r.stdout.strip())
    return r.stdout.strip()

print("开始监控tar传输进度...\n")
for i in range(3):
    print(f"\n{'='*55} 第{i+1}次检查 {time.strftime('%H:%M:%S')} {'='*55}")
    monitor()
    if i < 2:
        print("\n等待60秒...")
        time.sleep(60)
