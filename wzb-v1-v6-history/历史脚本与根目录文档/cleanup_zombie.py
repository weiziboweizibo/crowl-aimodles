import subprocess

def ssh21(cmd, timeout=15):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip()

print("清理僵尸进程 + 最终确认\n")

out = ssh21(r'''
echo "=== 僵尸进程详情 ==="
ps -p 644804 -o pid,ppid,state,%cpu,%mem,rss,command --no-headers 2>/dev/null

echo ""
echo "=== 查找父进程 ==="
PPID=$(ps -p 644804 -o ppid= 2>/dev/null | tr -d ' ')
echo "父进程PID: $PPID"
ps -p $PPID -o pid,%cpu,%mem,command --no-headers 2>/dev/null || echo "父进程不存在"

echo ""
echo "=== 尝试清理 ==="
# 方法1: 如果父进程是训练管理器, 也一起杀
if [ -n "$PPID" ] && kill -0 $PPID 2>/dev/null; then
    PARENT_CMD=$(ps -p $PPID -o command= 2>/dev/null | head -c 100)
    echo "父进程命令: $PARENT_CMD"
    # 尝试让父进程回收子进程
    kill -CHLD $PPID 2>/dev/null || true
    sleep 2
fi

# 再次检查
if ps -p 644804 -o state= --no-headers 2>/dev/null | grep -q Z; then
    echo "僵尸仍存在(无害,不占资源)"
    echo "僵尸进程不占CPU/内存, 只占一个PID槽位"
else
    echo "✅ 僵尸已被回收"
fi

echo ""
echo "=== 最终系统状态 ==="
echo "--- 负载 ---"
uptime
echo ""
echo "--- 内存 ---"
free -h | head -2
echo ""
echo "--- CPU TOP5 (确认训练进程消失) ---"
ps aux --sort=-%cpu | head -6
''')
print(out)
