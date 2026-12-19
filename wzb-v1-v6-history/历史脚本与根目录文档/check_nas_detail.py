import paramiko

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

commands = [
    "ps -p 2499871 -o pid,state,etime,%cpu,%mem 2>/dev/null",
    "ps -p 2993644 -o pid,state,etime,%cpu,%mem 2>/dev/null",
    "ps -p 2993645 -o pid,state,etime,%cpu,%mem 2>/dev/null",
    "ls -la NAS_VOLUME/keji_sucai/v42_infinite_dataset/raw/b_text/wiki_eu.xml.bz2 2>/dev/null",
    "ls -la NAS_VOLUME/keji_sucai/v42_infinite_dataset/raw/d_dialects/fleurs/ 2>&1 | head -10",
    "du -sh NAS_VOLUME/keji_sucai/v42_infinite_dataset/raw/d_dialects/fleurs/ 2>/dev/null",
    "du -sh NAS_VOLUME/keji_sucai/v42_infinite_dataset/raw/ 2>/dev/null",
    "ls -lt NAS_VOLUME/keji_sucai/v42_infinite_dataset/raw/*/ 2>/dev/null | head -15",
]

for cmd in commands:
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=15)
    out = stdout.read().decode().strip()
    print(f"CMD: {cmd}")
    print(f"  => {out or '(empty)'}")
    print()

ssh.close()
