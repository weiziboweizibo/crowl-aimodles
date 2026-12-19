import subprocess

def ssh21(cmd, timeout=15):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip(), r.returncode

print("Step 1: 连通性测试...")
out, rc = ssh21('echo OK && uptime')
if rc != 0 or 'OK' not in out:
    print(f"❌ 无法连接 .21: {out}")
    exit(1)
print(f"✅ {out}")

print("\nStep 2: WDC磁盘挂载...")
out, _ = ssh21('mountpoint -q DISK_ROOT && echo MOUNTED || echo NOT_MOUNTED')
print(out)
if 'NOT_MOUNTED' in out:
    print("  尝试挂载...")
    out, _ = ssh21('mount /dev/sda1 DISK_ROOT 2>/dev/null || ntfs-3g /dev/sda1 DISK_ROOT -o force; mountpoint -q DISK_ROOT && echo OK || echo FAIL')
    print(f"  {out}")

print("\nStep 3: 已有数据...")
out, _ = ssh21('du -sh DISK_ROOT/v42_dataset_raw/ 2>/dev/null || echo EMPTY')
print(f"  {out}")

print("\nStep 4: NAS连通性...")
out, _ = ssh21('ssh -o StrictHostKeyChecking=no -o ConnectTimeout=8 REDACTED_USER@REDACTED_NAS_HOST "echo NAS_OK" 2>&1 | head -1')
print(f"  {out}")
