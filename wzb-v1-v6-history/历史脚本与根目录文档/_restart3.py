import subprocess, time

ssh = r"C:\Windows\System32\OpenSSH\ssh.exe"
server = "REDACTED_USER@REDACTED_GPU_HOST"

# Stop old training
r = subprocess.run([ssh, "-p", "22", server,
    "tmux kill-session -t train_textonly 2>/dev/null; pkill -f launch_v2_04b 2>/dev/null"],
    capture_output=True, text=True, timeout=10)
time.sleep(2)

# Start new
r = subprocess.run([ssh, "-p", "22", server,
    "cd /REDACTED_HOME/minimind-o-master && tmux new-session -d -s train_textonly 'python launch_v2_04b_textonly.py 2>&1 | tee training_output.log'"],
    capture_output=True, text=True, timeout=15)

time.sleep(10)

# Verify
r = subprocess.run([ssh, "-p", "22", server,
    "tail -12 /REDACTED_HOME/minimind-o-master/training_output.log 2>/dev/null; echo '===LOG==='; ls -lh /REDACTED_HOME/minimind-o-master/training_v52_04b_textonly.log 2>/dev/null; echo '===CKPT==='; ls -lh /REDACTED_HOME/minimind-o-master/checkpoints_v52_04b_textonly/ 2>/dev/null | head -5"],
    capture_output=True, text=True, timeout=15)
print(r.stdout[-1500:])
if r.stderr: print("ERR:", r.stderr[:300])
