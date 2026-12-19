import subprocess

def ssh21(cmd, timeout=20):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip()

print("=== 检查各大数据集的文件格式和内容样例 ===\n")

out = ssh21(r'''
echo "--- fineweb_edu 格式 ---"
ls MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/fineweb_edu/ | head -5
find MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/fineweb_edu/ -maxdepth 1 -type f | head -3
echo ""

echo "--- fineweb 格式 ---"
ls MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/fineweb/ | head -5
find MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/fineweb -maxdepth 1 -type f | head -3
echo ""

echo "--- c4_clean 格式 ---"
ls MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/c4_clean/ | head -5
find MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/c4_clean/ -maxdepth 2 -type f | head -5
echo ""

echo "--- pile_dedup 格式 ---"
ls MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/pile_dedup/ | head -5
find MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/pile_dedup/ -maxdepth 2 -type f | head -5
echo ""

echo "--- wikipedia_hf 格式 ---"
ls MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/wikipedia_hf/ | head -5
echo ""

echo "--- cosmopedia 格式 ---"
ls MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/cosmopedia/ | head -5
find MOUNT_ROOT/新加卷/v42_dataset_raw/cosmopedia/ -maxdepth 2 -type f | head -3
echo ""

echo "--- openwebtext 格式 ---"
ls MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/openwebtext/ | head -5
find MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/openwebtext/ -maxdepth 2 -type f | head -3
echo ""

echo "--- c_code 目录(代码) ---"
ls MOUNT_ROOT/新加卷/v42_dataset_raw/c_code/ | head -10
du -sh MOUNT_ROOT/新加卷/v42_dataset_raw/c_code/*/ 2>/dev/null | sort -rh | head -8
''')
print(out)
