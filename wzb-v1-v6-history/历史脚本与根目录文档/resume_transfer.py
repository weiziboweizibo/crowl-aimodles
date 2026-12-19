import subprocess

def ssh21(cmd, timeout=20):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip()

print("获取NAS目录列表 + 启动续传...\n")

# 获取NAS子目录列表(不扫描大小)
dirs_out = ssh21('ssh -o StrictHostKeyChecking=no -o ConnectTimeout=8 REDACTED_USER@REDACTED_NAS_HOST "ls -1 NAS_VOLUME/科研素材/v42_infinite_dataset/raw/"')
dir_list = [d for d in dirs_out.split('\n') if d.strip()]
print(f"NAS源端目录({len(dir_list)}个): {', '.join(dir_list)}")

# 检查本地已有数据
local_out = ssh21('du -sb MOUNT_ROOT/新加卷/v42_dataset_raw/*/ 2>/dev/null')
# 构建已有目录集合
existing = set()
for line in local_out.split('\n'):
    if line.strip():
        parts = line.split('\t')
        if len(parts) >= 2:
            name = parts[1].replace('MOUNT_ROOT/新加卷/v42_dataset_raw/', '').rstrip('/')
            existing.add(name)

print(f"\n本地已有目录({len(existing)}个): {', '.join(sorted(existing))}")

# 找出需要传输的目录
need_transfer = [d for d in dir_list if d not in existing]
if not need_transfer:
    print("\n所有目录都已存在! 检查是否有未完成的...")
else:
    print(f"\n需要新建传输的目录: {need_transfer}")

N = len(dir_list)
TARGET = "MOUNT_ROOT/新加卷/v42_dataset_raw"

# 启动续传脚本
batch_cmd = f'''
set -e
mkdir -p /var/log/rsync_nas
> /var/log/rsync_nas/resume.log
TARGET="{TARGET}"
COUNT=0
TOTAL={N}

echo "=== 续传启动 $(date) ==="
echo "目标: $TARGET"
echo ""

for D in {' '.join(dir_list)}; do
    COUNT=$((COUNT+1))
    
    # 检查是否已完成(>10MB认为基本完成)
    SIZE_BYTES=$(du -sb "$TARGET/$D/" 2>/dev/null | cut -f1)
    if [ -n "$SIZE_BYTES" ] && [ "$SIZE_BYTES" -gt 10485760 ]; then
        SIZE_H=$(du -sh "$TARGET/$D/" 2>/dev/null | cut -f1)
        echo "[$COUNT/$TOTAL] SKIP $D (已有 $SIZE_H)" >> /var/log/rsync_nas/resume.log
        continue
    fi
    
    echo "[$COUNT/$TOTAL] START $D $(date +%H:%M:%S)" >> /var/log/rsync_nas/resume.log
    
    nohup bash -c '
        ssh -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -o ServerAliveCountMax=9999 \
            REDACTED_USER@REDACTED_NAS_HOST \
            "cd NAS_VOLUME/科研素材/v42_infinite_dataset/raw && tar cf - {PLACEHOLDER}" \
        | tar xf - -C {TARGET}/
        echo "[DONE] {PLACEHOLDER} $(date)" >> /var/log/rsync_nas/resume.log
    ' > /dev/null 2>&1 &
    
    echo "  PID=$!" >> /var/log/rsync_nas/resume.log
    sleep 1
done

echo ""
echo "=== 启动完成 $(date) ==="
sleep 5
echo "--- 活跃tar进程 ---"
ps aux | grep "[t]ar" | grep -v grep | head -15
echo "--- 目标总量 ---"
du -sh $TARGET/
df -h MOUNT_ROOT/新加卷 | tail -1
cat /var/log/rsync_nas/resume.log
'''

# 正确的变量替换版本
cmd = f'''set -e
mkdir -p /var/log/rsync_nas > /var/log/rsync_nas/resume.log
TARGET="MOUNT_ROOT/新加卷/v42_dataset_raw"
COUNT=0
for D in {' '.join(dir_list)}; do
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
cat /var/log/rsync_nas/resume_log
'''

r = subprocess.run(
    ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
     '-o', 'ConnectTimeout=30', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
    capture_output=True, text=True, timeout=90,
    stdin=subprocess.DEVNULL
)

print(f"\n{r.stdout.strip()}")
if r.stderr.strip():
    for l in r.stderr.split('\n'):
        if l.strip() and 'warning' not in l.lower():
            print(f"  {l}")
