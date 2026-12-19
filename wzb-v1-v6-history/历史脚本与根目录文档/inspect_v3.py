import subprocess

def ssh21(cmd, timeout=15):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip()

# 检查data子目录和文件类型
checks = [
    ("fineweb_eduDATA_ROOT", "ls MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/fineweb_eduDATA_ROOT/ | head -5; file $(ls MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/fineweb_eduDATA_ROOT/* 2>/dev/null | head -1) 2>/dev/null"),
    ("finewebDATA_ROOT",     "ls MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/finewebDATA_ROOT/ | head -5; file $(ls MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/finewebDATA_ROOT/* 2>/dev/null | head -1) 2>/dev/null"),
    ("c4_clean",        "ls MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/c4_clean/en.noblocklist/ | head -5"),
    ("pile_dedupDATA_ROOT", "ls MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/pile_dedupDATA_ROOT/ | head -8"),
    ("cosmopediaDATA_ROOT", "ls MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/cosmopediaDATA_ROOT/ | head -5; file $(ls MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/cosmopediaDATA_ROOT/* 2>/dev/null | head -1) 2>/dev/null"),
    ("openwebtext",     "ls MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/openwebtext/plain_text/ | head -5"),
    ("wikipedia_hf样例","head -c 500 MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/wikipedia_hf/20231101.ab 2>/dev/null || echo '无法读取'"),
    ("c_code大小",      "du -sh MOUNT_ROOT/新加卷/v42_dataset_raw/c_code/*/ 2>/dev/null | sort -rh | head -6"),
]

for name, cmd in checks:
    out = ssh21(cmd)
    print(f"--- {name} ---")
    print(out[:400])
    print()
