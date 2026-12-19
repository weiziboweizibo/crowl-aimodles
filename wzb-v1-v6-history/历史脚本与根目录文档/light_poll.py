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
    out = ssh21('ps aux|grep "[t]ar xf"|grep -v grep|wc|awk "{print $1}"; df -h MOUNT_ROOT/新加卷 | tail -1 | awk "{print $3, $4}"')
    print(f"[{time.strftime('%H:%M:%S')}] tar进程={out.split(chr(10))[0]}  磁盘: {out.split(chr(10))[-1] if chr(10) in out else out}")
    if i < 2:
        time.sleep(120)
