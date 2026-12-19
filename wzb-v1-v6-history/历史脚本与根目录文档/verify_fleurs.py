import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

print("=== Verifying FLEURS Download Status ===\n")

cmds = [
    ("[1] HF CLI Process", "ps aux | grep 'hf download.*fleurs' | grep -v grep"),
    ("[2] HF Process Details (PID 500109)", "ps -p 500109 -o pid,state,etime,%cpu,%mem,rss,cmd 2>/dev/null || echo 'Process not found'"),
    ("[3] Network Activity", "cat /proc/net/dev | grep -E '(eth0|bond)' | head -1; sleep 2; cat /proc/net/dev | grep -E '(eth0|bond)' | head -1"),
    ("[4] FLEURS Size", "du -sh NAS_VOLUME/keji_sucai/v42_infinite_dataset/raw/d_dialects/fleurs/"),
    ("[5] Incomplete files remaining", "find NAS_VOLUME/keji_sucai/v42_infinite_dataset/raw/d_dialects/fleurs/.cache -name '*.incomplete' 2>/dev/null | wc -l; find NAS_VOLUME/keji_sucai/v42_infinite_dataset/raw/d_dialects/fleurs/.cache -name '*.incomplete' 2>/dev/null"),
    ("[6] HF Log output", "tail -20 NAS_VOLUME/keji_sucai/v42_infinite_dataset/nas_download_scripts/logs/hf_fleurs_main.log 2>/dev/null || echo 'No log at expected path'; ls -lt /tmp/*fleur* NAS_VOLUME/keji_sucai/v42_infinite_dataset/nas_download_scripts/logs/*fleur* 2>/dev/null | head -5"),
    ("[7] All download-related processes", "ps aux | grep -iE '(hf|aria2c|download|curl)' | grep -v grep | grep -v 'download_mgr\|download_serv'"),
]

for title, cmd in cmds:
    print(f"--- {title} ---")
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=20)
    out = stdout.read().decode().strip()
    if out:
        print(out)
    else:
        print("  (empty)")
    print()

ssh.close()
print("=== Done ===")
