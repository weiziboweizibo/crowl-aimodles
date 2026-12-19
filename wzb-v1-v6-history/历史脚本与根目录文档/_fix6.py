import subprocess

ssh = r"C:\Windows\System32\OpenSSH\ssh.exe"
server = "REDACTED_USER@REDACTED_GPU_HOST"

# Write a fix script to server via heredoc-like approach
# Use base64 to avoid all escaping issues
import base64

fix_py = '''path="/REDACTED_HOME/minimind-o-master/trainer/train_v52_04b_textonly.py"
f=open(path,"rb");c=f.read();f.close()
# Find and fix best_step line
c=c.replace(b"_save_checkpoint(best_step,", b"_save_checkpoint('best_step',")
f=open(path,"wb");f.write(c);f.close()
# Show result
f=open(path,"rb");c2=f.read();f.close()
idx=c2.find(b"best_step")
if idx>=0:
    print("FOUND:", c2[idx-20:idx+60])
else:
    print("NOT FOUND")
print("DONE")
'''

encoded = base64.b64encode(fix_py.encode()).decode()
cmd = "echo %s | base64 -d | python3" % encoded

r = subprocess.run([ssh, "-p", "22", server, cmd],
                   capture_output=True, text=True, timeout=15)
print(r.stdout)
if r.stderr: print("STDERR:", r.stderr[:300])
