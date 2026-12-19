import subprocess

ssh = r"C:\Windows\System32\OpenSSH\ssh.exe"
server = "REDACTED_USER@REDACTED_GPU_HOST"

fix = r'''path="/REDACTED_HOME/minimind-o-master/trainer/train_v52_04b_textonly.py"
f=open(path);c=f.read();f.close()
# Fix remaining quote issue
import re
c=re.sub(r'_save_checkpoint\(best_step,', "_save_checkpoint('best_step',", c)
f=open(path,"w");f.write(c);f.close()
# Verify
for i,line in enumerate(c.split(chr(10)),1):
    if 'best_step' in line:
        print("L%d: %s" % (i, line.strip()))
'''

r = subprocess.run([ssh, "-p", "22", server, "python3 -c '%s'" % fix],
                   capture_output=True, text=True, timeout=15)
print(r.stdout)
if r.stderr: print("ERR:", r.stderr[:300])

# Check training status
r2 = subprocess.run([ssh, "-p", "22", server,
    "tail -5 /REDACTED_HOME/minimind-o-master/training_output.log 2>/dev/null; echo '---'; ps aux | grep launch | grep -v grep"],
    capture_output=True, text=True, timeout=10)
print(r2.stdout)
