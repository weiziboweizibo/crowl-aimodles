import paramiko

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

# Use the correct Chinese path
base = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

commands = [
    f"du -sh {base}/ 2>/dev/null",
    f"ls -lt {base}/ 2>/dev/null | head -15",
    f"du -sh {base}/*/ 2>/dev/null | sort -rh | head -15",
    f"ls -la {base}/d_dialects/ 2>/dev/null | head -10",
    # Check what the shell scripts are doing
    "cat /proc/2993644/cmdline 2>/dev/null | tr '\\0' ' '; echo",
    "cat /proc/2499871/cmdline 2>/dev/null | tr '\\0' ' '; echo",
    # Check children of shell scripts
    "pstree -p 2993644 2>/dev/null || ps --ppid 2993644 2>/dev/null",
    "pstree -p 2499871 2>/dev/null || ps --ppid 2499871 2>/dev/null",
]

for cmd in commands:
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=15)
    out = stdout.read().decode().strip()
    err = stderr.read().decode().strip()
    print(f"CMD: {cmd}")
    if out:
        print(f"  OUT: {out}")
    if err:
        print(f"  ERR: {err}")
    if not out and not err:
        print("  (empty)")
    print()

ssh.close()
