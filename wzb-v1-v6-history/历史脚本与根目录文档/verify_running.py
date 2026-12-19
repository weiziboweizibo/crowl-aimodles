import subprocess
r = subprocess.run(['C:\\Windows\\System32\\OpenSSH\\ssh.exe','-o','StrictHostKeyChecking=no','-o','ConnectTimeout=10','REDACTED_USER@REDACTED_GPU_HOST','ps aux|grep "[t]ar xf"|grep -v grep|wc -l; echo "---"; du -sh MOUNT_ROOT/新加卷/v42_dataset_raw/; echo "---"; cat /var/log/rsync_nas/resume.log 2>/dev/null | head -20'], capture_output=True, text=True, timeout=15, stdin=subprocess.DEVNULL)
print(r.stdout.strip())
