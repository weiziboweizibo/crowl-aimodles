import subprocess

ssh = r"C:\Windows\System32\OpenSSH\ssh.exe"
server = "REDACTED_USER@REDACTED_GPU_HOST"

# Complete rewrite of the relevant section via Python on server
fix_script = '''
path = "/REDACTED_HOME/minimind-o-master/trainer/train_v52_04b_textonly.py"
f = open(path, "r")
c = f.read()
f.close()

# 1. Fix _save_interval line (clean up)
old1 = "_save_interval = 60  # 每1分钟(60秒)保存一次(1800秒)保存一次"
new1 = "_save_interval = 60  # 每1分钟保存一次"
c = c.replace(old1, new1)

# 2. Replace the bad step_best_loss block (using dir() is wrong - causes UnboundLocalError)
old2 = """                # 实时最佳loss追踪: 每步都检查是否历史最低
                if step_best_loss not in dir():
                    step_best_loss = float(inf)
                if loss_val < step_best_loss:
                    step_best_loss = loss_val
                    _save_checkpoint(best_step, current_loss=step_best_loss)

                # 定时保存：每1分钟"""
new2 = """                # 实时最佳loss追踪: 每步都检查是否历史最低
                if loss_val < step_best_loss:
                    step_best_loss = loss_val
                    _save_checkpoint('best_step', current_loss=step_best_loss)

                # 定时保存：每1分钟"""
c = c.replace(old2, new2)

# 3. Initialize step_best_loss before the training loop
old3 = "    global_step = 0"
new3 = """    global_step = 0
    step_best_loss = float('inf')  # 全局历史最低loss追踪"""
c = c.replace(old3, new3)

f = open(path, "w")
f.write(c)
f.close()

# Verify
print("=== 验证修改 ===")
for i, line in enumerate(c.split("\\n"), 1):
    if "step_best_loss" in line or ("_save_interval" in line and "=" in line):
        print("  L%d: %s" % (i, line.strip()))
'''

r = subprocess.run([ssh, "-p", "22", server, "python3 -c '%s'" % fix_script],
                   capture_output=True, text=True, timeout=15)
print(r.stdout)
if r.stderr and "Traceback" in r.stderr:
    print("ERROR:", r.stderr[:500])
elif r.stderr:
    pass  # ignore warnings

if "OK" not in r.stdout or "验证" not in r.stdout:
    print("Fix may have failed, checking...")
