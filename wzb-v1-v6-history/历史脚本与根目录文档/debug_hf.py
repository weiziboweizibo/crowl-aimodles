import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

print("=== Debug: Why HF CLI Dies ===\n")

# Use find to get the actual path (avoids encoding issues)
cmds = [
    # Find fleurs dir via pattern matching
    ("[1] Find fleurs directory", "find NAS_VOLUME -maxdepth 5 -name 'fleurs' -type d 2>/dev/null"),
    # Check if the path works at all
    ("[2] Test path access", "ls -la NAS_VOLUME/ 2>/dev/null | head -5; echo '---'; ls NAS_VOLUME/*/v42_infinite_dataset/raw/d_dialects/fleurs/ 2>/dev/null | head -3 || echo 'path failed'"),
    # Check the log for crash info
    ("[3] Check HF logs", "find NAS_VOLUME -name 'hf_fleurs*' -newer NAS_VOLUME 2>/dev/null | head -5; echo '---'; cat /tmp/hf_fleurs_direct.log 2>/dev/null | tail -30 || echo 'no tmp log'; find NAS_VOLUME -path '*logs*hf_fleurs*' -exec tail -20 {} \\; 2>/dev/null || echo 'no logs found'"),
    # Try running hf interactively to see error
    ("[4] Run hf download with visible output", "export PATH=/REDACTED_HOME/.local/bin:$PATH; export HF_ENDPOINT=https://hf-mirror.com; cd NAS_VOLUME/keji_sucai/v42_infinite_dataset/raw/d_dialects/fleurs && timeout 15 /REDACTED_HOME/.local/bin/hf download google/fleurs --resume --max-workers 2 2>&1 | head -50"),
]

for title, cmd in cmds:
    print(f"--- {title} ---")
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=30)
    out = stdout.read().decode()
    err = stderr.read().decode()
    if out:
        print(out[:1000])
    if err:
        print(f"ERR: {err[:500]}")
    print()

ssh.close()
