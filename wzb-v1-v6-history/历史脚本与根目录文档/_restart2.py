import subprocess

ssh = r"C:\Windows\System32\OpenSSH\ssh.exe"
server = "REDACTED_USER@REDACTED_GPU_HOST"

cmds = [
    'tmux kill-session -t train_textonly 2>/dev/null; pkill -f launch_v2_04b 2>/dev/null; sleep 2',
    'cd /REDACTED_HOME/minimind-o-master && tmux new-session -d -s train_textonly "python launch_v2_04b_textonly.py 2>&1 | tee training_output.log"',
]

for cmd in cmds:
    r = subprocess.run([ssh, "-p", "22", server, cmd],
                       capture_output=True, text=True, timeout=15)
    if r.stderr: print("WARN:", r.stderr[:200])

import time; time.sleep(8)

# Verify
r = subprocess.run([ssh, "-p", "22", server,
    "tail -5 /REDACTED_HOME/minimind-o-master/training_output.log 2>/dev/null"],
    capture_output=True, text=True, timeout=10)
print(r.stdout[-500:])
