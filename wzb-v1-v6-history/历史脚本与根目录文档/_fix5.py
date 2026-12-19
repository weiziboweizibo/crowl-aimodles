import subprocess

ssh = r"C:\Windows\System32\OpenSSH\ssh.exe"
server = "REDACTED_USER@REDACTED_GPU_HOST"

fix = r'''path="/REDACTED_HOME/minimind-o-master/trainer/train_v52_04b_textonly.py"
f=open(path);c=f.read();f.close()
c=c.replace("_save_checkpoint(best_step,","_save_checkpoint('best_step',")
f=open(path,"w");f.write(c);f.close()
for i,line in enumerate(c.split(chr(10)),1):
    if "best_step" in line:
        print("L%d: %s" % (i, line.strip()))
print("DONE")
'''

r = subprocess.run([ssh, "-p", "22", server, "python3 -c '%s'" % fix],
                   capture_output=True, text=True, timeout=15)
print(r.stdout)
if "ERR" in str(r.stderr) or "Traceback" in str(r.stderr):
    print("STDERR:", r.stderr[:400])
