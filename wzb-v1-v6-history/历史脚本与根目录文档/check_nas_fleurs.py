import paramiko

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

base = "NAS_VOLUME/科研素材/v42_infinite_dataset"

# Check FLEURS dir details
commands = [
    # FLEURS subdirectory contents
    f"ls -la {base}/raw/d_dialects/fleurs/ 2>/dev/null",
    f"du -sh {base}/raw/d_dialects/fleurs/*/ 2>/dev/null | sort -rh",
    
    # Check the download script itself
    f"head -50 {base}/nas_download_scripts/download_v15_allfix.sh 2>/dev/null",
    
    # Check if there are any nohup.out or log files
    f"ls -lt {base}/nas_download_scripts/*.log {base}/nas_download_scripts/*.out /tmp/nohup* /tmp/hf* 2>/dev/null | head -10",
    
    # Check dmesg for OOM or kill events
    "dmesg | grep -iE '(oom|kill|hf|python)' | tail -20 2>/dev/null || echo 'no dmesg access'",
    
    # Check system log for relevant entries
    "journalctl --since '2 hours ago' 2>/dev/null | grep -iE '(kill|oom|hf|download)' | tail -15 2>/dev/null || echo 'no journalctl'",
    
    # Check memory usage history
    "free -h",
    
    # Check curl download progress
    "ls -la NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/wiki_eu* 2>/dev/null; du -h NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/wiki_eu* 2>/dev/null",
]

for cmd in commands:
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=15)
    out = stdout.read().decode().strip()
    print(f"\n{'='*60}")
    print(f"CMD: {cmd}")
    print(f"{'='*60}")
    if out:
        print(out)
    else:
        print("(empty)")

ssh.close()
