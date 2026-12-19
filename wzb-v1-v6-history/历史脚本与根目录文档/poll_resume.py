import subprocess, time

def ssh21(cmd, timeout=15):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip()

print("续传进度监控\n")
for i in range(3):
    now = time.strftime('%H:%M:%S')
    out = ssh21(f'echo "---{now}---" && du -sh MOUNT_ROOT/新加卷/v42_dataset_raw/ && ps aux | grep "[t]ar xf" | grep -v grep | wc | awk "{{print}}"')
    print(f"[第{i+1}次] {now}")
    print(out)
    if i < 2:
        time.sleep(120)
