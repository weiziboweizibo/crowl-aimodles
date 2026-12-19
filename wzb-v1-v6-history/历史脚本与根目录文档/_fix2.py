import subprocess

ssh = r"C:\Windows\System32\OpenSSH\ssh.exe"
server = "REDACTED_USER@REDACTED_GPU_HOST"

# Write fix script to server, then run it
fix = r'''path="/REDACTED_HOME/minimind-o-master/trainer/train_v52_04b_textonly.py"
f=open(path);c=f.read();f.close()
c=c.replace("_save_interval = 60  # 每1分钟(60秒)保存一次(1800秒)保存一次","_save_interval = 60  # 每1分钟保存一次")
c=c.replace("_save_checkpoint(best_step,","_save_checkpoint('best_step',")
f=open(path,"w");f.write(c);f.close()
print("OK")
'''

r = subprocess.run([ssh, "-p", "22", server, "python3 -c '%s'" % fix],
                   capture_output=True, text=True, timeout=15)
print(r.stdout)
if r.stderr: print("ERR:", r.stderr[:300])
