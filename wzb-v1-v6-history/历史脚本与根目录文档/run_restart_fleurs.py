import paramiko
import os
import time

LOCAL_SCRIPT = r"c:\Users\REDACTED_USER\Desktop\WZB-MODLE\restart_fleurs.sh"
NAS_BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts"
NAS_SCRIPT = f"{NAS_BASE}/restart_fleurs.sh"

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())

try:
    ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)
    print("=== Connected to NAS ===\n")

    # Ensure log directory exists
    print("[0] Ensuring directories exist...")
    cmds = f"mkdir -p {NAS_BASE}/logs 2>/dev/null; echo 'dirs ready'"
    stdin, stdout, stderr = ssh.exec_command(cmds, timeout=10)
    print(f"    {stdout.read().decode().strip()}")

    # Upload script via SFTP
    print(f"[1] Uploading script to NAS...")
    sftp = ssh.open_sftp()
    
    try:
        sftp.put(LOCAL_SCRIPT, NAS_SCRIPT)
        sftp.chmod(NAS_SCRIPT, 0o755)
        print(f"    ✅ Uploaded: {NAS_SCRIPT}")
    except Exception as e:
        print(f"    ⚠️ SFTP error: {e}")
        print("    Trying alternative: writing via shell...")
        
        # Read local file content
        with open(LOCAL_SCRIPT, 'r', encoding='utf-8') as f:
            script_content = f.read()
        
        # Write via heredoc approach - escape for remote shell
        import base64
        encoded = base64.b64encode(script_content.encode('utf-8')).decode('ascii')
        cmd = f"echo '{encoded}' | base64 -d > {NAS_SCRIPT} && chmod +x {NAS_SCRIPT} && echo 'written ok'"
        stdin, stdout, stderr = ssh.exec_command(cmd, timeout=15)
        result = stdout.read().decode().strip()
        err = stderr.read().decode().strip()
        print(f"    Result: {result}")
        if err:
            print(f"    Err: {err}")
    
    sftp.close()

    # Verify file exists
    stdin, stdout, stderr = ssh.exec_command(f"ls -la {NAS_SCRIPT} 2>&1", timeout=10)
    print(f"\n[1b] File check:\n{stdout.read().decode().strip()}")

    # Execute the restart script
    print(f"\n[2] Executing FLEURS restart + acceleration...")
    stdin, stdout, stderr = ssh.exec_command(
        f'bash {NAS_SCRIPT}',
        timeout=90,
        get_pty=True
    )
    
    output = stdout.read().decode()
    err = stderr.read().decode()
    
    if output:
        lines = output.strip().split('\n')
        for line in lines[-60:]:
            print(line)
    if err:
        err_lines = err.strip().split('\n')[:10]
        for line in err_lines:
            print(f"STDERR: {line}")

except Exception as e:
    print(f"ERROR: {e}")
finally:
    ssh.close()
