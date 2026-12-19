import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

print("=== Status Check (PID=520147) ===\n")

cmds = [
    ("Process", "ps -p 520147 -o pid,state,%cpu,rss,etime,wchan 2>/dev/null || echo DEAD"),
    ("Log", "cat /tmp/fleurs_direct.log 2>/dev/null || echo NO_LOG"),
    ("Stdout", "tail -20 /tmp/fleurs_direct.out 2>/dev/null"),
    ("Net 10s", 'RX1=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); sleep 10; RX2=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); echo "$(( (RX2-RX1)/1048576 ))MB/$(( (RX2-RX1)/10485760 ))MBps"'),
    ("FLEURS size", "du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs/"),
]

for title, cmd in cmds:
    print("--- " + title + " ---")
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=25)
    out = stdout.read().decode().strip()
    if out:
        print(out)
    print()

ssh.close()
