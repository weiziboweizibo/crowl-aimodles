import subprocess

def ssh21(cmd, timeout=20):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip()

out = ssh21(r'''
echo "=== 强制停止所有传输进程 ==="

# 1. 杀所有bash父进程(包含tar管道的bash -c)
pkill -9 -f "bash -c.*tar cf" 2>/dev/null; echo "kill bash-c"
# 2. 杀所有tar
pkill -9 -f "tar " 2>/dev/null; echo "kill tar"
# 3. 杀所有连NAS的ssh
pkill -9 -f "ssh.*REDACTED_USER@REDACTED_NAS_HOST" 2>/dev/null; echo "kill ssh-nas"

sleep 3

echo ""
echo "=== 残留检查 ==="
echo "tar: $(ps aux | grep '[t]ar' | grep -v grep | wc -l) 个"
echo "ssh-NAS: $(ps aux | grep '[s]sh.*REDACTED_USER' | grep -v grep | wc -l) 个"
echo "bash-c-tar: $(ps aux | grep '[b]ash -c.*tar' | grep -v grep | wc -l) 个"

echo ""
echo "=== 最终数据量 ==="
du -sh DISK_ROOT/v42_dataset_raw/

echo ""
echo "=== 各目录(断点续传参考) ==="
du -sh DISK_ROOT/v42_dataset_raw/*/ 2>/dev/null | sort -rh

echo ""
mkdir -p /var/log/rsync_nas
cat > /var/log/rsync_nas/TRANSFER_PROGRESS.txt << 'EOF'
=== NAS->WDC 传输进度 (已停止) ===
时间: $(date)
源: NAS:NAS_VOLUME/科研素材/v42_infinite_dataset/raw/
目标: DISK_ROOT/v42_dataset_raw/
总量: $(du -sh DISK_ROOT/v42_dataset_raw/ | cut -f1)
EOF
echo "$(date)" >> /var/log/rsync_nas/TRANSFER_PROGRESS.txt
echo "总量: $(du -sh DISK_ROOT/v42_dataset_raw/ | cut -f1)" >> /var/log/rsync_nas/TRANSFER_PROGRESS.txt
echo "" >> /var/log/rsync_nas/TRANSFER_PROGRESS.txt
du -sh DISK_ROOT/v42_dataset_raw/*/ 2>/dev/null | sort -rh >> /var/log/rsync_nas/TRANSFER_PROGRESS.txt
echo "✅ 进度已保存"
''')
print(out)
