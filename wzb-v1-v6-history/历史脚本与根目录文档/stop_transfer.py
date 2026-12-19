import subprocess

def ssh21(cmd, timeout=20):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip()

print("=" * 55)
print("停止tar数据传输 + 记录进度", __import__('time').strftime('%H:%M:%S'))
print("=" * 55)

out = ssh21(r'''
echo "=== 停止前: 当前数据量 ==="
du -sh DISK_ROOT/v42_dataset_raw/
echo ""

echo "=== 停止前: 活跃tar/ssh进程数 ==="
echo "tar解压: $(ps aux | grep '[t]ar xf' | grep -v grep | wc -l) 个"
echo "ssh连接NAS: $(ps aux | grep '[s]sh.*REDACTED_USER' | grep -v grep | wc -l) 个"
echo ""

echo "=== 停止所有tar传输进程 ==="

# 杀掉所有tar管道相关进程
pkill -f "tar cf.*raw/" 2>/dev/null && echo "已发送 SIGTERM 到 tar cf (NAS端打包)" || echo "无tar cf进程"
pkill -f "tar xf.*v42_dataset_raw" 2>/dev/null && echo "已发送 SIGTERM 到 tar xf (本地解压)" || echo "无tar xf进程"
sleep 3

# 强制杀残留
pkill -9 -f "tar cf.*raw/" 2>/dev/null; pkill -9 -f "tar xf.*v42_dataset_raw" 2>/dev/null
sleep 2

REMAIN=$(ps aux | grep '[t]ar' | grep -v grep | wc -l)
echo ""
if [ "$REMAIN" -eq 0 ]; then
    echo "✅ 所有tar进程已停止"
else
    echo "⚠️ 仍有 $REMAIN 个tar进程:"
    ps aux | grep '[t]ar' | grep -v grep
fi

echo ""
echo "=== 停止后: 最终数据量 ==="
du -sh DISK_ROOT/v42_dataset_raw/
echo ""

echo "=== 各目录完成情况(用于断点续传) ==="
du -sh DISK_ROOT/v42_dataset_raw/*/ 2>/dev/null | sort -rh

echo ""
echo "=== 磁盘空间 ==="
df -h DISK_ROOT | tail -1

echo ""
echo "=== 记录进度到文件(用于开机后续传) ==="
cat > /var/log/rsync_nas/TRANSFER_PROGRESS.txt << 'PROG'
=== NAS -> WDC 数据传输进度记录 ===
源: REDACTED_USER@REDACTED_NAS_HOST:NAS_VOLUME/科研素材/v42_infinite_dataset/raw/
目标: DISK_ROOT/v42_dataset_raw/
方式: tar+SSH管道 (逐目录)
PROG
echo "时间: $(date)" >> /var/log/rsync_nas/TRANSFER_PROGRESS.txt
echo "总量: $(du -sh DISK_ROOT/v42_dataset_raw/ | cut -f1)" >> /var/log/rsync_nas/TRANSFER_PROGRESS.txt
echo "" >> /var/log/rsync_nas/TRANSFER_PROGRESS.txt
echo "各目录:" >> /var/log/rsync_nas/TRANSFER_PROGRESS.txt
du -sh DISK_ROOT/v42_dataset_raw/*/ 2>/dev/null | sort -rh >> /var/log/rsync_nas/TRANSFER_PROGRESS.txt
echo "✅ 进度已保存到 /var/log/rsync_nas/TRANSFER_PROGRESS.txt"

echo ""
echo "=== DONE ==="
''')
print(out)
