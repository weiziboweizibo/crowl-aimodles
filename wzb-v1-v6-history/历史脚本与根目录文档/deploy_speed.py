import subprocess, base64

def ssh21(cmd, timeout=20):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip()

# 获取目录列表
dirs_out = ssh21('ssh -o StrictHostKeyChecking=no -o ConnectTimeout=8 REDACTED_USER@REDACTED_NAS_HOST "ls -1 NAS_VOLUME/科研素材/v42_infinite_dataset/raw/"')
dir_list = [d for d in dirs_out.split('\n') if d.strip()]
N = len(dir_list)

# 生成脚本
script_lines = [
    '#!/bin/bash',
    'TARGET="MOUNT_ROOT/新加卷/v42_dataset_raw"',
    'mkdir -p /var/log/rsync_nas',
    '',
    '# 清理旧进程',
    'pkill -9 -f "tar " 2>/dev/null || true',
    'pkill -9 -f "ssh.*REDACTED_USER" 2>/dev/null || true',
    'sleep 2',
    '',
    f'echo "SPEED_RESUME_START $(date)"',
    f'echo "DIRS={N}"',
    '',
]

COUNT = 0
for D in dir_list:
    COUNT += 1
    script_lines.append(f'# [{COUNT}/{N}] {D}')
    script_lines.append(f'SZ=$(du -sb "$TARGET/{D}/" 2>/dev/null|cut -f1)')
    script_lines.append(f'if [ -n "$SZ" ] && [ "$SZ" -gt 524288000 ]; then')
    script_lines.append(f'    echo "[{COUNT}/{N}] SKIP {D} (done)"')
    script_lines.append(f'    continue')
    script_lines.append(f'fi')
    script_lines.append(f'echo "[{COUNT}/{N}] START {D} $(date +%H:%M:%S)"')
    script_lines.append(
        f'nohup bash -c \'ssh -o StrictHostKeyChecking=no -o ServerAliveInterval=15 '
        f'-o ServerAliveCountMax=9999 -o Compression=no REDACTED_USER@REDACTED_NAS_HOST '
        f'\\"cd NAS_VOLUME/科研素材/v42_infinite_dataset/raw && tar cf - {D}\\" '
        f'| tar xf - -C $TARGET/; echo DONE_{COUNT} >> /var/log/rsync_nas/speed.log\' '
        f'> /dev/null 2>&1 &'
    )
    script_lines.append('sleep 0.5')
    script_lines.append('')

script_lines += [
    '',
    'echo "ALL_LAUNCHED $(date)"',
    'sleep 8',
    'echo "TAR_COUNT: $(ps aux | grep \\"[t]ar xf\\" | grep -v grep | wc -l)"',
    'du -sh $TARGET/',
    'df -h MOUNT_ROOT/新加卷 | tail -1',
]

script_content = '\n'.join(script_lines)
encoded = base64.b64encode(script_content.encode()).decode()

# 写入
write_result = ssh21(f'echo "{encoded}" | base64 -d > /var/log/rsync_nas/speed.sh && chmod +x /var/log/rsync_nas/speed.sh && echo WRITE_OK')
print(f"写脚本: {write_result}")

# 执行(后台模式, 不等完成)
exec_result = ssh21('nohup bash /var/log/rsync_nas/speed.sh > /var/log/rsync_nas/speed_launch.log 2>&1 & echo BG_PID=$!')
print(f"启动: {exec_result}")

# 等待后检查
import time; time.sleep(12)

check = ssh21('ps aux | grep "[t]ar xf" | grep -v grep | wc | awk "{print $1}"; du -sh MOUNT_ROOT/新加卷/v42_dataset_raw/')
print(f"\n检查: {check}")
