import subprocess
import time

print("=" * 65)
print("用系统SSH命令连接 REDACTED_GPU_HOST - " + time.strftime('%H:%M:%S'))
print("=" * 65)

# 方法1: 用系统ssh命令(可能行为不同)
print("\n[方式1] 系统ssh命令:")

cmds = [
    # REDACTED_USER无密码
    'ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 -o BatchMode=yes REDACTED_USER@REDACTED_GPU_HOST "hostname; uname -a; free -h; df -h; ip addr" 2>&1',
    # REDACTED_USER带密码通过sshpass
    'sshpass -p "" ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 REDACTED_USER@REDACTED_GPU_HOST "echo OK" 2>&1',
]

for cmd in cmds:
    print(f"\n  尝试: {cmd[:80]}...")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20)
    if result.returncode == 0:
        print(f"  ✅ 成功! 输出:\n{result.stdout[:500]}")
    else:
        err = result.stderr[:200] if result.stderr else "(无stderr)"
        out = result.stdout[:200] if result.stdout else "(无stdout)"
        print(f"  ❌ 失败 rc={result.returncode}")
        print(f"     stdout: {out}")
        print(f"     stderr: {err}")

# 方法2: paramiko但使用None作为password(表示不发送密码)
print("\n[方式2] paramiko None password:")
import paramiko
ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
try:
    transport = ssh.get_transport()
    transport.connect(hostname='REDACTED_GPU_HOST', port=22, username='REDACTED_USER', password=None,
                       allow_agent=False, look_for_keys=False)
    print("  ✅ 无密码连接成功!")
    i,o,e = ssh.exec_command("hostname && uname -a && free -h | head -3 && df -h | head -8")
    print(o.read().decode('utf-8','replace')[:800])
    ssh.close()
except Exception as ex:
    print(f"  ❌ 失败: {ex}")

# 方法3: 检查是否需要交互式键盘认证
print("\n[方式3] 检查SSH banner和auth methods:")
try:
    sock = socket.socket()
    sock.settimeout(10)
    sock.connect(('REDACTED_GPU_HOST', 22))
    banner = sock.recv(4096).decode(errors='replace')
    print(f"  SSH Banner:\n{banner}")
    
    # Send SSH version identification
    import socket as sck
    sock2 = sck.socket(sck.AF_INET, sck.SOCK_STREAM)
    sock2.settimeout(10)
    sock2.connect(('REDACTED_GPU_HOST', 22))
    data = sock2.recv(1024)
    print(f"  Server: {data.decode(errors='replace').strip()}")
    sock2.close()
except Exception as e:
    print(f"  错误: {e}")

# 方法4: 用expect风格的交互(模拟键盘登录)
print("\n[方式4] 尝试 pexpect/interact:")
# 检查是否有sshpass可用
sp_check = subprocess.run(['which', 'sshpass'], capture_output=True, text=True)
if sp_check.returncode == 0:
    cmd = 'sshpass -p "" ssh -o StrictHostKeyChecking=no -o PreferredAuthentications=keyboard-interactive,password -o PubkeyAuthentication=no REDACTED_USER@REDACTED_GPU_HOST "echo SUCCESS; hostname" 2>&1'
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=15)
    print(f"  sshpass结果: rc={r.returncode}")
    print(f"  stdout: {r.stdout[:300]}")
    print(f"  stderr: {r.stderr[:300]}")
else:
    print("  sshpass 未安装")

print("\n" + "="*65)
