"""SSH to server: kill chat_app, restart training"""
import subprocess

ssh = r"C:\Windows\System32\OpenSSH\ssh.exe"
server = "REDACTED_USER@REDACTED_GPU_HOST"

cmds = [
    # 1. 查看当前状态
    'echo "=== 当前进程 ===" && nvidia-smi --query-compute-apps=pid,used_memory,name --format=csv,noheader',
    # 2. 停掉 chat_app (释放 ~4.6GB 显存)
    'echo "=== 停止 chat_app ===" && pkill -f "main.py.*chat_app" || echo "chat_app not running"',
    # 3. 确认释放
    'sleep 2 && nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader,nounits',
    # 4. 重启训练
    'echo "=== 重启训练 ===" && cd /REDACTED_HOME/minimind-o-master && tmux kill-session -t train_textonly 2>/dev/null; tmux new-session -d -s train_textonly "python launch_v2_04b_textonly.py 2>&1 | tee training_output.log"',
    # 5. 确认训练启动
    'sleep 5 && tmux list-sessions && nvidia-smi --query-compute-apps=pid,used_memory,name --format=csv,noheader',
]

for cmd in cmds:
    print(f"\n>>> {cmd[:80]}")
    result = subprocess.run(
        [ssh, "-p", "22", server, cmd],
        capture_output=True, text=True, timeout=30
    )
    print(result.stdout[-500:] if len(result.stdout) > 500 else result.stdout)
    if result.stderr:
        print(f"  STDERR: {result.stderr[-200:]}")
