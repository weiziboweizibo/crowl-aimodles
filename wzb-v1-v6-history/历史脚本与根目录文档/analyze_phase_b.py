import subprocess

def ssh21(cmd, timeout=20):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip()

print("=" * 65)
print("Phase-B 文本数据 缺口分析")
print("计划目标: ~600GB (B1中文270G + B2英文180G + B3多语言150G)")
print("=" * 65)

# 检查 b_text 和 phase_b_text 目录内容
out = ssh21(r'''
echo "=== b_text 内容 (顶层) ==="
ls MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/ 2>/dev/null | head -30
echo ""
echo "=== b_text 子目录大小 ==="
du -sh MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/*/ 2>/dev/null | sort -rh | head -20
echo ""
echo "=== phase_b_text 内容 ==="
ls MOUNT_ROOT/新加卷/v42_dataset_raw/phase_b_text/ 2>/dev/null | head -20
echo ""
du -sh MOUNT_ROOT/新加卷/v42_dataset_raw/phase_b_text/*/ 2>/dev/null | sort -rh | head -15
''')
print(out)
