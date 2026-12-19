"""修改服务器训练脚本: 1) 每1分钟保存 2) 每步loss历史最低时立即保存"""
import subprocess

ssh = r"C:\Windows\System32\OpenSSH\ssh.exe"
server = "REDACTED_USER@REDACTED_GPU_HOST"
script = "/REDACTED_HOME/minimind-o-master/trainer/train_v52_04b_textonly.py"

# 先备份
print(">>> 备份原文件...")
subprocess.run([ssh, "-p", "22", server, "cp %s %s.bak" % (script, script)],
               capture_output=True, timeout=10)

# === 改动1: _save_interval 从 1800 改为 60 ===
print(">>> [1/3] 改保存间隔: 30min -> 1min...")
r = subprocess.run([ssh, "-p", "22", server,
    "sed -i 's/_save_interval = 1800.*每30分钟/_save_interval = 60  # 每1分钟(60秒)保存一次/' %s" % script],
    capture_output=True, text=True, timeout=10)
print(r.stdout[-200:] if r.stdout else "OK")
if r.stderr: print("  STDERR:", r.stderr[-200:])

# === 改动2: 在 step 循环内，log_every 块之后，添加 per-step best loss 追踪 ===
# 在 "定时保存" 那行之前插入新逻辑
print(">>> [2/3] 添加 per-step 历史最低 loss 即时保存...")

patch_code = '''
                # 实时最佳loss追踪: 每步都检查是否历史最低
                if 'step_best_loss' not in dir():
                    step_best_loss = float('inf')
                if loss_val < step_best_loss:
                    step_best_loss = loss_val
                    _save_checkpoint('best_step', current_loss=step_best_loss)
'''

# 用 python 在服务器上做精确替换（sed 多行太脆弱）
python_patch = '''
import re

path = "/REDACTED_HOME/minimind-o-master/trainer/train_v52_04b_textonly.py"
with open(path, "r") as f:
    content = f.read()

# 在 "# 定时保存" 行之前插入 per-step best loss 检查
old = "                # 定时保存：每30分钟"
new = """                # 实时最佳loss追踪: 每步都检查是否历史最低
                if 'step_best_loss' not in dir():
                    step_best_loss = float('inf')
                if loss_val < step_best_loss:
                    step_best_loss = loss_val
                    _save_checkpoint('best_step', current_loss=step_best_loss)

                # 定时保存：每1分钟"""

content = content.replace(old, new)

with open(path, "w") as f:
    f.write(content)

print("PATCH OK")
'''

r = subprocess.run([ssh, "-p", "22", server, "python3 -c '%s'" % python_patch],
                   capture_output=True, text=True, timeout=15)
print(r.stdout.strip() if r.stdout else "")
if r.stderr: print("  STDERR:", r.stderr[:300])

# === 改动3: 也更新定时保存注释 ===
print(">>> [3/3] 更新定时保存注释...")
subprocess.run([ssh, "-p", "22", server,
    "sed -i 's/# 定时保存：每30分钟/# 定时保存：每1分钟/' %s" % script],
    capture_output=True, text=True, timeout=10)

# === 验证 ===
print("\n>>> 验证修改结果:")
for keyword in ["_save_interval", "step_best_loss", "best_step", "定时保存"]:
    r = subprocess.run([ssh, "-p", "22", server,
        "grep -n '%s' %s | head -5" % (keyword, script)],
        capture_output=True, text=True, timeout=10)
    for line in r.stdout.strip().split('\n'):
        if line:
            print("  ", line)
