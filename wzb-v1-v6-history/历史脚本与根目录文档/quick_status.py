import subprocess
r = subprocess.run(['C:\\Windows\\System32\\OpenSSH\\ssh.exe','-o','StrictHostKeyChecking=no','-o','ConnectTimeout=10','REDACTED_USER@REDACTED_GPU_HOST','ps aux|grep "[t]ar xf"|grep -v grep|wc|awk "{print $1}"; du -sh MOUNT_ROOT/新加卷/v42_dataset_raw/'], capture_output=True, text=True, timeout=15, stdin=subprocess.DEVNULL)
print("tar进程:", r.stdout.strip())
print("stderr:", r.stderr.strip()[:200])
