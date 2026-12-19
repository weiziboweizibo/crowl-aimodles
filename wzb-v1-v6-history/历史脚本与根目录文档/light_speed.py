import subprocess, time

def ssh21(cmd, timeout=15):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip()

for i in range(3):
    out = ssh21('ps aux|grep "[t]ar xf"|grep -v grep|wc|awk "{print $1}"; df MOUNT_ROOT/新加卷 | tail -1 | awk "{print $3, $4}"')
    parts = out.split()
    tar_count = parts[0] if parts else "?"
    used = parts[1] if len(parts)>1 else "?"
    avail = parts[2] if len(parts)>2 else "?"
    print(f"[{time.strftime('%H:%M:%S')}] tar={tar_count}  已用={used}  剩余={avail}")
    if i < 2:
        time.sleep(120)
