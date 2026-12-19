import subprocess
r = subprocess.run(['C:\\Windows\\System32\\OpenSSH\\ssh.exe','-o','StrictHostKeyChecking=no','-o','ConnectTimeout=10','REDACTED_USER@REDACTED_GPU_HOST','echo OK && uptime'], capture_output=True, text=True, timeout=15, stdin=subprocess.DEVNULL)
print("STDOUT:", r.stdout)
print("STDERR:", r.stderr[:300] if r.stderr else "")
print("RC:", r.returncode)
