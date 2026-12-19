import subprocess, time
r = subprocess.run(['C:\\Windows\\System32\\OpenSSH\\ssh.exe','-o','StrictHostKeyChecking=no','-o','ConnectTimeout=10','REDACTED_USER@REDACTED_GPU_HOST','pkill -9 -f "tar " 2>/dev/null; pkill -9 -f "ssh.*REDACTED_USER" 2>/dev/null; sleep 2; ps aux|grep "[t]ar"|grep -v grep|wc -l; du -sh DISK_ROOT/v42_dataset_raw/'], capture_output=True, text=True, timeout=20, stdin=subprocess.DEVNULL)
print("STDOUT:", repr(r.stdout))
print("STDERR:", repr(r.stderr))
print("RC:", r.returncode)
