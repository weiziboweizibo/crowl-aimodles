"""重启训练（应用新的checkpoint保存策略）"""
import subprocess

ssh = r"C:\Windows\System32\OpenSSH\ssh.exe"
server = "REDACTED_USER@REDACTED_GPU_HOST"

cmds = [
    'echo "=== 停止旧训练 ===" && tmux kill-session -t train_textonly 2>/dev/null; pkill -f launch_v2_04b 2>/dev/null; sleep 2; echo "已停止"',
    'echo "=== 验证修改 ===" && grep -n "_save_interval\\|step_best_loss\\|best_step" /REDACTED_HOME/minimind-o-master/trainer/train_v52_04b_textonly.py | head -10',
    'echo "=== 重启训练 ===" && cd /REDACTED_HOME/minimind-o-master && tmux new-session -d -s train_textonly "python launch_v2_04b_textonly.py 2>&1 | tee training_output.log" && echo "已启动"',
    'sleep 8 && echo "=== 确认运行 ===" && tail -10 /REDACTED_HOME/minimind-o-master/training_output.log 2>/dev/null',
]

for cmd in cmds:
    print("\n>>> %s" % cmd[:60])
    r = subprocess.run([ssh, "-p", "22", server, cmd],
                       capture_output=True, text=True, timeout=30)
    out = r.stdout[-600:] if len(r.stdout) > 600 else r.stdout
    print(out)
    if r.stderr: print("  STDERR:", r.stderr[:200])
