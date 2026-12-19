import subprocess, base64

ssh = r"C:\Windows\System32\OpenSSH\ssh.exe"
server = "REDACTED_USER@REDACTED_GPU_HOST"

fix = b'''path="/REDACTED_HOME/minimind-o-master/trainer/train_v52_04b_textonly.py"
f=open(path,"rb");c=f.read();f.close()
c=c.replace(b"float(inf)", b"float('inf')")
f=open(path,"wb");f.write(c);f.close()
print("OK")
'''
encoded = base64.b64encode(fix).decode()
r = subprocess.run([ssh, "-p", "22", server, "echo %s | base64 -d | python3" % encoded],
                   capture_output=True, text=True, timeout=10)
print(r.stdout)
if r.stderr: print("ERR:", r.stderr[:200])

# Restart
r2 = subprocess.run([ssh, "-p", "22", server,
    "tmux kill-session -t train_textonly 2>/dev/null; sleep 1; cd /REDACTED_HOME/minimind-o-master && tmux new-session -d -s train_textonly 'python launch_v2_04b_textonly.py 2>&1 | tee training_output.log'"],
    capture_output=True, text=True, timeout=15)

import time; time.sleep(8)
r3 = subprocess.run([ssh, "-p", "22", server,
    "tail -5 /REDACTED_HOME/minimind-o-master/training_output.log 2>/dev/null"],
    capture_output=True, text=True, timeout=10)
print(r3.stdout[-400:])
