"""修复服务器训练脚本的两个小问题"""
import subprocess

ssh = r"C:\Windows\System32\OpenSSH\ssh.exe"
server = "REDACTED_USER@REDACTED_GPU_HOST"
script = "/REDACTED_HOME/minimind-o-master/trainer/train_v52_04b_textonly.py"

fix_script = '''
path = "/REDACTED_HOME/minimind-o-master/trainer/train_v52_04b_textonly.py"
with open(path, "r") as f:
    content = f.read()

# Fix 1: 清理 _save_interval 行的残留文字
content = content.replace(
    "_save_interval = 60  # 每1分钟(60秒)保存一次(1800秒)保存一次",
    "_save_interval = 60  # 每1分钟保存一次"
)

# Fix 2: best_step 缺少引号
content = content.replace(
    "_save_checkpoint(best_step,",
    "_save_checkpoint('best_step',"
)

with open(path, "w") as f:
    f.write(content)

# 验证
for kw in ["_save_interval = 60", "'best_step'", "step_best_loss"]:
    for i, line in enumerate(content.split('\\n'), 1):
        if kw in line and 'save' in line.lower() or (kw == '_save_interval = 60' and kw in line):
            print("  L%d: %s" % (i, line.strip()))
            break

print("FIX OK")
'''

r = subprocess.run([ssh, "-p", "22", server, "python3 -c '%s'" % fix_script],
                   capture_output=True, text=True, timeout=15)
print(r.stdout)
if r.stderr: print("STDERR:", r.stderr[:300])
