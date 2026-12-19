import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

print("=== Extended Speed Check ===\n")

LOG_FILE = "/tmp/hf_fleurs_v5.log"
PID = "509301"

# Check current state
print("[1] Process status...")
cmd = 'ps -p ' + PID + ' -o pid,state,%cpu,rss,etime 2>/dev/null || echo DEAD'
stdin, stdout, stderr = ssh.exec_command(cmd, timeout=10)
print(stdout.read().decode())

# Check log for actual download activity
print("\n[2] Full log tail...")
cmd = 'tail -40 ' + LOG_FILE + ' 2>/dev/null'
stdin, stdout, stderr = ssh.exec_command(cmd, timeout=10)
print(stdout.read().decode())

# Network speed over 15s
print("\n[3] Network speed (15s sample)...")
cmd = 'RX1=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); sleep 15; RX2=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); MB=$(( (RX2-RX1)/1048576 )); echo "${MB}MB in 15s (~$((MB/15)) MB/s)"'
stdin, stdout, stderr = ssh.exec_command(cmd, timeout=25)
print(stdout.read().decode())

# FLEURS size
print("\n[4] FLEURS size...")
cmd = 'du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs/'
stdin, stdout, stderr = ssh.exec_command(cmd, timeout=10)
print(stdout.read().decode())

# Incomplete files
print("\n[5] Incomplete count...")
cmd = 'find NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs/.cache -name "*.incomplete" 2>/dev/null | wc -l'
stdin, stdout, stderr = ssh.exec_command(cmd, timeout=10)
print("  Count: " + stdout.read().decode().strip())

ssh.close()
