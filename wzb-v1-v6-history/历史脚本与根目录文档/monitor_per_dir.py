import subprocess, time

def ssh21(cmd, timeout=20):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip()

print("逐目录tar传输进度监控\n")
for i in range(3):
    now = time.strftime('%H:%M:%S')
    out = ssh21(r'''echo "=== $now ===" && echo "--- 总量 ---" && du -sh DISK_ROOT/v42_dataset_raw/ && echo "--- 各目录 ---" && du -sh DISK_ROOT/v42_dataset_raw/*/ 2>/dev/null | sort -rh && echo "--- 进程数 ---" && ps aux | grep "[t]ar xf" | grep -v grep | wc -l && echo "个tar解压进程" && echo "--- 磁盘 ---" && df -h DISK_ROOT | tail -1''')
    
    print(f"\n{'='*55} 第{i+1}次检查 {now} {'='*55}")
    print(out)
    if i < 2:
        print("\n⏳ 等待120秒...")
        time.sleep(120)
