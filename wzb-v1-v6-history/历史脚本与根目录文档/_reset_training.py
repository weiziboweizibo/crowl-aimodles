"""SSH: 删除 v52_04b_textonly 的 log + checkpoint，重启训练"""
import subprocess

ssh = r"C:\Windows\System32\OpenSSH\ssh.exe"
server = "REDACTED_USER@REDACTED_GPU_HOST"

cmds = [
    # 1. 查看当前状态
    'echo "=== 当前训练进程 ===" && ps aux | grep train_v52 | grep -v grep',
    'echo "=== 当前 checkpoint ===" && ls -lh /REDACTED_HOME/minimind-o-master/checkpoints_v52_04b_textonly/ 2>/dev/null || echo "目录不存在"',
    'echo "=== 当前日志 ===" && ls -lh /REDACTED_HOME/minimind-o-master/training_output.log /REDACTED_HOME/minimind-o-master/logs/ 2>/dev/null || echo "无日志文件"',
    '',
    # 2. 停止训练
    'echo "=== 停止训练 ===" && tmux kill-session -t train_textonly 2>/dev/null; sleep 1; pkill -f train_v52 2>/dev/null; echo "已停止"',
    '',
    # 3. 删除 checkpoint
    'echo "=== 删除 checkpoint ===" && rm -rf /REDACTED_HOME/minimind-o-master/checkpoints_v52_04b_textonly/* && echo "checkpoint 已清空" && ls /REDACTED_HOME/minimind-o-master/checkpoints_v52_04b_textonly/',
    '',
    # 4. 删除日志
    'echo "=== 删除日志 ===" && rm -f /REDACTED_HOME/minimind-o-master/training_output.log && rm -rf /REDACTED_HOME/minimind-o-master/logs/* 2>/dev/null; echo "日志已清空"',
    '',
    # 5. 确认显存释放
    'sleep 2 && nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader,nounits',
    '',
    # 6. 重启训练
    'echo "=== 重启训练 ===" && cd /REDACTED_HOME/minimind-o-master && tmux new-session -d -s train_textonly "python launch_v2_04b_textonly.py 2>&1 | tee training_output.log" && echo "训练已启动"',
    '',
    # 7. 确认
    'sleep 5 && tmux list-sessions && tail -20 /REDACTED_HOME/minimind-o-master/training_output.log 2>/dev/null',
]

for cmd in cmds:
    print("\n>>> %s" % cmd[:80])
    result = subprocess.run(
        [ssh, "-p", "22", server, cmd],
        capture_output=True, text=True, timeout=30
    )
    print(result.stdout[-800:] if len(result.stdout) > 800 else result.stdout)
    if result.stderr:
        print("  STDERR: %s" % result.stderr[-200:])
