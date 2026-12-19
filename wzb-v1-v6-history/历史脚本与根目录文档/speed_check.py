import subprocess, time

def ssh21(cmd, timeout=15):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip()

print("等待90秒后检查增长...\n")
time.sleep(90)

out = ssh21('ps aux | grep "[t]ar xf" | grep -v grep | wc -l; echo "---"; du -sh MOUNT_ROOT/新加卷/v42_dataset_raw/; echo "---"; df -h MOUNT_ROOT/新加卷 | tail -1')
lines = out.split('\n')
print(f"tar进程: {lines[0]}")
print(f"数据量: {lines[1] if len(lines)>1 else '?'}")
print(f"磁盘:   {lines[-1] if lines else '?'}")

print("\n各目录:")
out2 = ssh21('du -sh MOUNT_ROOT/新加卷/v42_dataset_raw/*/ 2>/dev/null | sort -rh', timeout=30)
for line in out2.split('\n'):
    if line.strip():
        print(f"  {line}")
