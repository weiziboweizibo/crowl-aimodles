import subprocess

def ssh21(cmd, timeout=10):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=8', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip()

# 最简检查
cmds = [
    "ls MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/fineweb_eduDATA_ROOT/ 2>/dev/null | head -3",
    "ls MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/c4_clean/en.noblocklist/ 2>/dev/null | head -3",
    "ls MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/pile_dedupDATA_ROOT/ 2>/dev/null | head -3",
    "ls MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/cosmopediaDATA_ROOT/ 2>/dev/null | head -3",
    "du -sh MOUNT_ROOT/新加卷/v42_dataset_raw/c_code/*/ 2>/dev/null | sort -rh | head -5",
]

for c in cmds:
    print(f"> {c[:60]}")
    try:
        o = ssh21(c)
        print(o[:200])
    except:
        print("(timeout)")
    print()
