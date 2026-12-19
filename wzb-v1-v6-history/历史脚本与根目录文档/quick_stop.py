import subprocess
def ssh21(c):
    r = subprocess.run(['C:\\Windows\\System32\\OpenSSH\\ssh.exe','-o','StrictHostKeyChecking=no','-o','ConnectTimeout=10','REDACTED_USER@REDACTED_GPU_HOST',c], capture_output=True, text=True, timeout=15, stdin=subprocess.DEVNULL)
    return r.stdout.strip()

print(ssh21('pkill -9 -f "tar " 2>/dev/null; pkill -9 -f "ssh.*REDACTED_USER" 2>/dev/null; sleep 2; echo "tar=$(ps aux|grep "[t]ar"|grep -v grep|wc -l)"; echo "ssh=$(ps aux|grep "[s]sh.*REDACTED_USER"|grep -v grep|wc -l)"; du -sh DISK_ROOT/v42_dataset_raw/; echo "---"; du -sh DISK_ROOT/v42_dataset_raw/*/ 2>/dev/null|sort -rh'))
