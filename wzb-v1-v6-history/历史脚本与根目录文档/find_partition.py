import subprocess

def ssh21(cmd, timeout=20):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip()

print("排查sda磁盘分区...\n")
out = ssh21(r'''
echo "=== lsblk 完整 ==="
lsblk -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINT 2>/dev/null

echo ""
echo "=== fdisk -l /dev/sda ==="
fdisk -l /dev/sda 2>/dev/null

echo ""
echo "=== parted /dev/sda print ==="
parted /dev/sda print 2>/dev/null || echo "parted不可用"

echo ""
echo "=== blkid ==="
blkid 2>/dev/null | grep -i sda

echo ""
echo "=== 所有大磁盘 ==="
lsblk -d -o NAME,SIZE,TYPE | grep -E "disk|9T|8T|7T|6T|5T|4T" 
''')
print(out)
