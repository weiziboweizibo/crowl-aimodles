import subprocess

def ssh21(cmd, timeout=20):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip()

# Step 1: 获取目录列表
dirs_out = ssh21('ssh -o StrictHostKeyChecking=no -o ConnectTimeout=8 REDACTED_USER@REDACTED_NAS_HOST "ls -1 NAS_VOLUME/科研素材/v42_infinite_dataset/raw/"')
dir_list = [d for d in dirs_out.split('\n') if d.strip()]
DL = ' '.join(dir_list)
N = len(dir_list)

print(f"目录数: {N}")

# Step 2: 写续传脚本到服务器
script = f'''#!/bin/bash
TARGET="MOUNT_ROOT/新加卷/v42_dataset_raw"
mkdir -p /var/log/rsync_nas
LOG="/var/log/rsync_nas/resume.log"
> "$LOG"

pkill -9 -f "tar " 2>/dev/null
pkill -9 -f "ssh.*REDACTED_USER" 2>/dev/null
sleep 2

echo "FULL_RESUME_START $(date)" >> "$LOG"

COUNT=0
for D in {DL}; do
    COUNT=$((COUNT+1))
    CUR=$(du -sh "$TARGET/$D/" 2>/dev/null | cut -f1)
    echo "[$COUNT/{N}] START $D (已有$CUR) $(date +%H:%M:%S)" >> "$LOG"
    
    nohup bash -c "ssh -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -o ServerAliveCountMax=9999 REDACTED_USER@REDACTED_NAS_HOST \\"cd NAS_VOLUME/科研素材/v42_infinite_dataset/raw && tar cf - $D\\" | tar xf - -C $TARGET/; echo DONE_$D_$(date) >> $LOG" > /dev/null 2>&1 &
    
    echo "PID=$!" >> "$LOG"
    sleep 1
done

echo "ALL_LAUNCHED $(date)" >> "$LOG"
'''

encoded = __import__('base64').b64encode(script.encode()).decode()
write_cmd = f'echo "{encoded}" | base64 -d > /var/log/rsync_nas/resume_all.sh && chmod +x /var/log/rsync_nas/resume_all.sh && echo SCRIPT_OK'
out = ssh21(write_cmd)
print(f"写脚本: {out}")

# Step 3: 执行
exec_out = ssh21('bash /var/log/rsync_nas/resume_all.sh && echo EXEC_OK')
print(f"执行结果:\n{exec_out}")

# Step 4: 验证
time.sleep(5)
check = ssh21('ps aux | grep "[t]ar xf" | grep -v grep | wc | awk "{print $1}"; du -sh MOUNT_ROOT/新加卷/v42_dataset_raw/')
print(f"\n验证: {check}")
