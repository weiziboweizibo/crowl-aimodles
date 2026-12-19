import subprocess
import time

print("=" * 60)
print("深度诊断tar传输状态", time.strftime('%H:%M:%S'))
print("=" * 60)

diag_cmd = r'''
echo "=== 主进程详情 ==="
ps aux | grep "544067" | grep -v grep

echo ""
echo "=== 子进程树 ==="
pstree -ap 544067 2>/dev/null || ps --ppid 544067 2>/dev/null

echo ""
echo "=== 所有ssh/tar相关进程 ==="
ps aux | grep -E "[s]sh.*REDACTED_USER|[t]ar" | grep -v grep

echo ""
echo "=== 网络连接状态 ==="
ss -tnp | grep ":22" | grep ESTAB | head -5
echo ""
echo "网络接口流量(eth0):"
cat /proc/net/dev | grep eth0 2>/dev/null || cat /proc/net/dev | grep -v lo: | grep -v Inter | grep -v face

echo ""
echo "=== 磁盘IO (iostat 1次) ==="
iostat -x 1 1 2>/dev/null | head -15 || echo "iostat不可用"

echo ""
echo "=== /var/log/rsync_nas/ 内容 ==="
ls -la /var/log/rsync_nas/ 2>/dev/null
echo ""
cat /var/log/rsync_nas/tar_full.log 2>/dev/null || echo "(空)"
'''

r = subprocess.run(
    ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
     '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', diag_cmd],
    capture_output=True, text=True, timeout=30,
    stdin=subprocess.DEVNULL
)
print(r.stdout.strip())
if r.stderr.strip():
    for l in r.stderr.split('\n'):
        if l.strip() and 'warning' not in l.lower():
            print(f"  [err] {l}")
