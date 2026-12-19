import subprocess

def ssh21(cmd, timeout=15):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip()

print("=== 瓶颈诊断 ===\n")

out = ssh21(r'''
echo "--- 活跃tar进程 ---"
ps aux | grep "[t]ar" | grep -v grep | wc | awk "{print \"总数: \"$1}"

echo ""
echo "--- 进程详情(看哪些在跑) ---"
ps aux | grep "[t]ar" | grep -v grep | awk "{printf \"PID=%s CPU=%s MEM=%s CMD=%.80s\n\",$2,$3,$4,$11}"

echo ""
echo "--- sdb(WDC)写入速度 ---"
iostat -d sdb 2 2 2>/dev/null | tail -3 || echo "iostat不可用"

echo ""
echo "--- 网络接口流量快照 ---"
cat /proc/net/dev | grep eno1np0

echo ""
echo "--- NAS端SSH连接数 ---"
ss -tnp | grep ":22" | grep ESTAB | wc | awk "{print $1\" 个活跃SSH连接到NAS\"}"
''')
print(out)
