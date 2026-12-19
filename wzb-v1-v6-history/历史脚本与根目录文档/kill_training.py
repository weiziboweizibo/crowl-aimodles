import subprocess

def ssh21(cmd, timeout=20):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip()

print("=" * 55)
print("停止高CPU训练进程 PID 644804")
print("=" * 55)

# 先确认进程信息
print("\n--- 停止前确认 ---")
out = ssh21(r'''echo "目标进程:" && ps -p 644804 -o pid,user,%cpu,%mem,etime,command --no-headers 2>/dev/null && echo "" && echo "系统负载(停止前):" && uptime''')
print(out)

print("\n--- 发送 SIGTERM (优雅停止) ---")
stop_out = ssh21(r'''
kill 644804 2>&1
sleep 3

if kill -0 644804 2>/dev/null; then
    echo "进程仍在运行, 发送 SIGTERM..."
    kill -TERM 644804 2>&1
    sleep 5
    
    if kill -0 644804 2>/dev/null; then
        echo "仍未退出, 强制 SIGKILL..."
        kill -9 644804 2>&1
        sleep 2
        
        if kill -0 644804 2>/dev/null; then
            echo "❌ 无法杀死!"
        else
            echo "✅ 已强制终止"
        fi
    else
        echo "✅ 已优雅终止 (SIGTERM)"
    fi
else
    echo "✅ 已立即终止 (SIGTERM)"
fi

echo ""
echo "=== 停止后状态 ==="
echo "--- 系统负载 ---"
uptime
echo ""
echo "--- 内存释放 ---"
free -h | head -2
echo ""
echo "--- 进程确认 ---"
ps -p 644804 -o pid,command --no-headers 2>/dev/null || echo "PID 644804 已不存在 ✅"
echo ""
echo "--- 当前CPU TOP5 ---"
ps aux --sort=-%cpu | head -6
''')
print(stop_out)
