import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

print("=== Extended Check (PID=512953) ===\n")

LOG = "/tmp/hf_fleurs_final.log"

# Check process, net speed (20s), log, size
checks = [
    ("Process", "ps -p 512953 -o pid,state,%cpu,rss,etime 2>/dev/null || echo DEAD"),
    ("Net 20s", 'RX1=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); sleep 20; RX2=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); MB=$(( (RX2-RX1)/1048576 )); echo "${MB}MB in 20s (~$((MB/20)) MB/s)"'),
    ("Full Log", 'cat ' + LOG + ' 2>/dev/null'),
    ("FLEURS size", "du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs/"),
    ("Incomplete files", 'find NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs/.cache -name "*.incomplete" 2>/dev/null | wc -l'),
]

for title, cmd in checks:
    print("--- " + title + " ---")
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=35)
    out = stdout.read().decode().strip()
    if out:
        print(out)
    print()

ssh.close()
