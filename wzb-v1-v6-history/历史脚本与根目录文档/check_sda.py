import subprocess
import time

print("=" * 65)
print("步骤1: 检查10.21的WDC硬盘(sda)并准备复制")
print(time.strftime('%H:%M:%S'))
print("=" * 65)

# 先检查sda分区情况
check_cmd = '''
echo "=== sda分区 ===";
lsblk /dev/sda -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINT,PARTLABEL;
echo "=== sda所有分区 ===";
lsblk -f /dev/sda;
echo "=== 已挂载分区 ===";
df -hT | grep sda || echo "sda未挂载";
echo "=== 可用挂载点 ===";
ls -ld MOUNT_ROOT DATA_ROOT /disk* 2>/dev/null;
echo "=== DONE ==="
'''

result = subprocess.run(
    ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
     '-o', 'ConnectTimeout=15', 'REDACTED_USER@REDACTED_GPU_HOST',
     'echo SDAPART; lsblk /dev/sda -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINT; echo MOUNTED; df -hT | grep -E "sda|MOUNT_ROOT|/disk"; echo AVAIL; ls -la MOUNT_ROOT/ DATA_ROOT/disk* 2>/dev/null; echo DONE'],
    capture_output=True, text=True, timeout=30,
    stdin=subprocess.DEVNULL
)

output = result.stdout.strip()
err = result.stderr.strip()
print(f"\n{output}")
if err:
    for l in err.split('\n'):
        if 'head' not in l and 'warning' not in l.lower() and l.strip():
            print(f"  [err] {l}")
