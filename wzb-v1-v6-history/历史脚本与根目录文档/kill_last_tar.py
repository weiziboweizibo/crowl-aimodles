import subprocess
r = subprocess.run(['C:\\Windows\\System32\\OpenSSH\\ssh.exe','-o','StrictHostKeyChecking=no','-o','ConnectTimeout=10','REDACTED_USER@REDACTED_GPU_HOST','kill -9 $(pgrep -f "tar ") 2>/dev/null; sleep 1; echo "tar剩余: $(ps aux|grep "[t]ar"|grep -v grep|wc|awk "{print $1}")"; du -sh DISK_ROOT/v42_dataset_raw/'], capture_output=True, text=True, timeout=15, stdin=subprocess.DEVNULL)
print(r.stdout)
