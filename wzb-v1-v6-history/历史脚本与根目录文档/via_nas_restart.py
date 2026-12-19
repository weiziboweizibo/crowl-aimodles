import paramiko
import time

print("=" * 65)
print("通过 NAS(.7) 中转连接 REDACTED_GPU_HOST 重启SSH")
print(time.strftime('%H:%M:%S'))
print("=" * 65)

# Step 1: Connect to NAS
print("\n[Step 1] 连接 NAS REDACTED_NAS_HOST...")
nas = paramiko.SSHClient()
nas.set_missing_host_key_policy(paramiko.AutoAddPolicy())
try:
    nas.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)
    print("  ✅ NAS连接成功!")
except Exception as e:
    print(f"  ❌ NAS连接失败: {e}")
    exit(1)

def nr(cmd, timeout=30):
    try:
        i,o,e = nas.exec_command(cmd, timeout=timeout)
        return o.read().decode('utf-8','replace').strip()
    except Exception as ex:
        return f"ERR: {ex}"

# Step 2: From NAS, check connectivity to .21
print("\n[Step 2] 从NAS检查到.21的连通性:")
ping_21 = nr("ping -c 2 -W 3 REDACTED_GPU_HOST 2>&1")
print(f"  Ping: {ping_21}")

port_check = nr("timeout 5 bash -c 'echo >/dev/tcp/REDACTED_GPU_HOST/22' && echo OPEN || echo CLOSED", 10)
print(f"  Port22: {port_check}")

# Step 3: Try SSH from NAS to .21
print("\n[Step 3] 从NAS尝试SSH到.21:")

# Try root/no password
ssh_result = nr("""ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 -o BatchMode=yes REDACTED_USER@REDACTED_GPU_HOST "echo SSH_OK; hostname" 2>&1""", 20)
print(f"  REDACTED_USER/空密码: {ssh_result[:150]}")

# If that fails, try with sshpass
if "SSH_OK" not in ssh_result:
    # Install sshpass on NAS if needed
    nr("which sshpass >/dev/null 2>&1 || opkg install sshpass 2>/dev/null || apt-get install -y sshpass 2>/dev/null || yum install -y sshpass 2>/dev/null", 30)
    
    ssh2 = nr("""sshpass -p "" ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 -o PreferredAuthentications=password -o PubkeyAuthentication=no REDACTED_USER@REDACTED_GPU_HOST "echo SSH_OK; hostname" 2>&1""", 20)
    print(f"  sshpass: {ssh2[:150]}")

# Step 4: If SSH works, restart sshd
if "SSH_OK" in ssh_result or "SSH_OK" in ssh2:
    print("\n[Step 4] 通过NAS重启.21的SSH服务:")
    
    # Check current sshd status
    ssd_status = nr("ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 REDACTED_USER@REDACTED_GPU_HOST 'systemctl status sshd | head -15; journalctl -u sshd --no-pager -n 10' 2>&1", 20)
    print(f"  sshd状态:\n{ssd_status[:500]}")
    
    # Restart sshd
    restart = nr("ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 REDACTED_USER@REDACTED_GPU_HOST 'systemctl restart sshd && echo RESTART_OK || echo RESTART_FAIL' 2>&1", 20)
    print(f"  重启结果: {restart}")
    
    # Verify
    time.sleep(3)
    verify = nr("ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 REDACTED_USER@REDACTED_GPU_HOST 'echo VERIFY_OK; hostname' 2>&1", 20)
    print(f"  验证: {verify[:100]}")
else:
    print("\n  ⚠️ 从NAS也无法SSH到.21，可能需要手动操作")
    
    # Try to use nc/telnet for diagnosis
    diag = nr("""
echo "--- 尝试nc ---"
nc -zv REDACTED_GPU_HOST 22 2>&1
echo "--- 尝试telnet ---"
(echo quit | timeout 8 telnet REDACTED_GPU_HOST 22) 2>&1
echo "--- nmap ---"
which nmap >/dev/null 2>&1 && nmap -p 22 REDACTED_GPU_HOST 2>&1 || echo no nmap
""", 30)
    print(f"\n  网络诊断:\n{diag}")

nas.close()
print("\n✅ 完成!")
