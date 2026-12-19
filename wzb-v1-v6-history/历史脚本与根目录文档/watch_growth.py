import subprocess, time

def check():
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST',
         '''echo "---$(date +%H:%M:%S)---" && du -sh DISK_ROOT/v42_dataset_raw/ && ls DISK_ROOT/v42_dataset_raw/ | tr '\\n' ' ' && echo "" && df -h DISK_ROOT | tail -1'''],
        capture_output=True, text=True, timeout=15,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip()

print("监控数据增长 (每60秒检查一次)\n")
prev = ""
for i in range(5):
    now = time.strftime('%H:%M:%S')
    cur = check()
    print(f"[{now}] 第{i+1}次")
    print(cur)
    
    if prev and prev.split()[0] != cur.split()[0]:
        print(f"   📈 数据量有变化!")
    prev = cur
    print()
    if i < 4:
        time.sleep(60)
