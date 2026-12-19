import paramiko
import sys

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())

try:
    ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)
    print("=== NAS Connected ===\n")

    # Command 1: Check all download processes
    print("--- [1] Download Processes ---")
    stdin, stdout, stderr = ssh.exec_command("ps aux | grep -E 'hf |python.*download' | grep -v grep", timeout=15)
    out = stdout.read().decode().strip()
    if out:
        print(out)
    else:
        print("  NO download processes found!")

    # Command 2: Check specific PID
    print("\n--- [2] PID 2474841 Status ---")
    stdin, stdout, stderr = ssh.exec_command("ps -p 2474841 -o pid,state,etime,%cpu,%mem,cmd 2>/dev/null || echo 'PROCESS_NOT_FOUND'", timeout=10)
    print(stdout.read().decode().strip())

    # Command 3: All related processes
    print("\n--- [3] All Related Processes ---")
    stdin, stdout, stderr = ssh.exec_command("ps aux | grep -iE '(hf|aria2c|download|wget|curl)' | grep -v grep", timeout=10)
    out = stdout.read().decode().strip()
    if out:
        print(out)
    else:
        print("  NONE found")

    # Command 4: Disk space
    print("\n--- [4] Disk Space ---")
    stdin, stdout, stderr = ssh.exec_command("df -h NAS_VOLUME/", timeout=10)
    print(stdout.read().decode().strip())

    # Command 5: FLEURS directory status
    print("\n--- [5] FLEURS Directory ---")
    stdin, stdout, stderr = ssh.exec_command("ls -lt NAS_VOLUME/keji_sucai/v42_infinite_dataset/raw/d_dialects/fleurs/ 2>/dev/null | head -5; echo '---'; stat NAS_VOLUME/keji_sucai/v42_infinite_dataset/raw/d_dialects/fleurs/ 2>/dev/null | grep -i modify", timeout=10)
    print(stdout.read().decode().strip() or "Cannot access fleurs dir")

    # Command 6: Network test
    print("\n--- [6] Network Connectivity Test ---")
    stdin, stdout, stderr = ssh.exec_command("ping -c 2 -W 3 hf-mirror.com 2>&1 | tail -3", timeout=15)
    print(stdout.read().decode().strip() or "No ping result")

    # Command 7: Check if hf CLI is responsive
    print("\n--- [7] HF CLI Test ---")
    stdin, stdout, stderr = ssh.exec_command("NAS_VOLUME/@appstore/py3k11/bin/python3 -m huggingface_hub.version 2>&1 | head -3", timeout=10)
    print(stdout.read().decode().strip() or "HF CLI not responding")

except Exception as e:
    print(f"ERROR: {e}")
finally:
    ssh.close()
