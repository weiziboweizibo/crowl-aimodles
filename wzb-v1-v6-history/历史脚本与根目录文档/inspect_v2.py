import subprocess

def ssh21(cmd, timeout=15):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip()

# 分步检查，避免find超时
checks = [
    ("fineweb_edu", "ls MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/fineweb_edu/ | head -8"),
    ("fineweb",     "ls MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/fineweb/ | head -8"),
    ("c4_clean",    "ls MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/c4_clean/ | head -8"),
    ("pile_dedup",  "ls MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/pile_dedup/ | head -8"),
    ("wikipedia_hf","ls MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/wikipedia_hf/ | head -8"),
    ("cosmopedia",  "ls MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/cosmopedia/ | head -8"),
    ("openwebtext", "ls MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/openwebtext/ | head -8"),
    ("c_code",      "ls MOUNT_ROOT/新加卷/v42_dataset_raw/c_code/ | head -10"),
]

for name, cmd in checks:
    out = ssh21(cmd)
    print(f"--- {name} ---")
    print(out[:300])
    print()
