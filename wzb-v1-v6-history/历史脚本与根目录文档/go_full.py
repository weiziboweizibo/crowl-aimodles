import subprocess, base64, time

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
DL = ' '.join(dir_list)
N = len(dir_list)

# 最简脚本: 无skip逻辑, 全部并行启动, tar覆盖写入
script = f'''#!/bin/bash
TARGET="MOUNT_ROOT/新加卷/v42_dataset_raw"
pkill -9 -f "tar " 2>/dev/null || true
pkill -9 -f "ssh.*REDACTED_USER" 2>/dev/null || true
sleep 2
for D in {DL}; do
    nohup bash -c "ssh -o StrictHostKeyChecking=no -o ServerAliveInterval=15 -o ServerAliveCountMax=9999 -o Compression=no REDACTED_USER@REDACTED_NAS_HOST \\"cd NAS_VOLUME/科研素材/v42_infinite_dataset/raw && tar cf - $D\\" | tar xf - -C $TARGET/" > /dev/null 2>&1 &
    sleep 0.3
done
echo LAUNCHED_$(date)
'''

encoded = base64.b64encode(script.encode()).decode()
ssh21(f'echo "{encoded}" | base64 -d > /var/log/rsync_nas/go.sh && chmod +x /var/log/rsync_nas/go.sh')

print("启动全量并行传输...")
ssh21('nohup bash /var/log/rsync_nas/go.sh > /var/log/rsync_nas/go.log 2>&1 &')
time.sleep(15)

out = ssh21('ps aux | grep "[t]ar xf" | grep -v grep | wc | awk "{print $1}"; echo "---"; du -sh MOUNT_ROOT/新加卷/v42_dataset_raw/')
print(f"\ntar进程数: {out.split(chr(10))[0]}")
print(f"数据量: {out.split(chr(10))[-1] if chr(10) in out else out}")
