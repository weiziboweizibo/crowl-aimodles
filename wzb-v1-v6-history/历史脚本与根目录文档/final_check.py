import subprocess
def ssh21(c, t=15):
    r = subprocess.run(['C:\\Windows\\System32\\OpenSSH\\ssh.exe','-o','StrictHostKeyChecking=no','-o','ConnectTimeout=10','REDACTED_USER@REDACTED_GPU_HOST',c], capture_output=True, text=True, timeout=t, stdin=subprocess.DEVNULL)
    return r.stdout.strip(), r.stderr.strip()

print("=== 当前传输状态 ===\n")
out, err = ssh21('echo "tar进程: $(ps aux|grep "[t]ar"|grep -v grep|wc -l) 个"; echo "ssh-NAS: $(ps aux|grep "[s]sh.*REDACTED_USER"|grep -v grep|wc|awk "{print $1}") 个"; echo "---数据量---"; du -sh DISK_ROOT/v42_dataset_raw/; echo "---各目录---"; du -sh DISK_ROOT/v42_dataset_raw/*/ 2>/dev/null|sort -rh; echo "---磁盘---"; df -h DISK_ROOT|tail-1')
print(out)
if err:
    for l in err.split('\n'):
        if l.strip() and 'warning' not in l.lower():
            print(f"  {l}")
