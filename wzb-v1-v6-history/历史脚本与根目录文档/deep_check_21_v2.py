import paramiko
import socket
import time

print("=" * 65)
print("REDACTED_GPU_HOST 深度检测 v2 -", time.strftime('%H:%M:%S'))
print("=" * 65)

# 先确认端口可达
try:
    s = socket.socket()
    s.settimeout(5)
    s.connect(('REDACTED_GPU_HOST', 22))
    banner = s.recv(1024).decode(errors='replace')
    s.close()
    print(f"\nSSH端口开放: {banner.strip()}")
except Exception as e:
    print(f"\n端口不可达: {e}")

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())

# 尝试REDACTED_USER空密码
connected = False
for attempt in range(3):
    try:
        ssh.connect('REDACTED_GPU_HOST', username='REDACTED_USER', password='', timeout=15,
                   allow_agent=False, look_for_keys=False)
        connected = True
        print(f"✅ 登录成功! (尝试 #{attempt+1})")
        break
    except paramiko.AuthenticationException:
        if attempt < 2:
            time.sleep(3)
            print(f"   重试中... ({attempt+1}/3)")
        else:
            print("❌ 认证失败")
    except Exception as e:
        print(f"❌ 错误: {e}")
        break

if not connected:
    # 尝试其他方式
    for user, pwd in [("REDACTED_USER","REDACTED_PASSWORD"), ("REDACTED_USER","REDACTED_USER"), ("REDACTED_USER","")]:
        try:
            ssh.connect('REDACTED_GPU_HOST', username=user, password=pwd, timeout=10)
            connected = True
            print(f"✅ 登录成功! ({user})")
            break
        except:
            continue

if not connected:
    print("\n所有认证方式均失败!")
    exit(1)

def r(cmd, timeout=60):
    try:
        i, o, e = ssh.exec_command(cmd, timeout=timeout)
        return o.read().decode('utf-8', errors='replace').strip()
    except Exception as ex:
        return f"ERR({type(ex).__name__}): {ex}"

# ===== 网络 =====
print("\n[网络连通性]")
tests = [
    ("网关", "ping -c2 -W2 REDACTED_GATEWAY 2>&1 | tail -1"),
    ("NAS(.7)", "ping -c2 -W2 REDACTED_NAS_HOST 2>&1 | tail -1"),
    ("DNS(223)", "ping -c2 -W3 223.5.5.5 2>&1 | tail -1"),
    ("DNS(114)", "ping -c2 -W3 114.114.114.114 2>&1 | tail -1"),
    ("GitHub", "curl -sI --connect-timeout8 https://github.com 2>&1 | head -2"),
    ("HF-Mirror", "curl -sI --connect-timeout8 https://hf-mirror.com 2>&1 | head -2"),
    ("GoogleStorage", "curl -sI --connect-timeout8 https://storage.googleapis.com 2>&1 | head -2"),
    ("OpenSLR", "curl -sI --connect-timeout8 https://www.openslr.org 2>&1 | head -2"),
    ("S3 AWS", "curl -sI --connect-timeout8 https://s3.amazonaws.com 2>&1 | head -2"),
    ("HuggingFace", "curl -sI --connect-timeout8 https://huggingface.co 2>&1 | head -2"),
]
for tn, tc in tests:
    tr = r(tc, timeout=18)
    if any(k in tr for k in ['bytes from','0% packet loss','200 OK','HTTP/1.1 200','HTTP/1.1 301','HTTP/1.1 302','Connected']):
        print(f"  ✅ {tn}")
    elif any(k in tr.lower() for k in ['timed out','100% loss']):
        print(f"  ❌ {tn}: 不通")
    elif 'connection refused' in tr.lower():
        print(f"  ❌ {tn}: 被拒")
    elif tr and len(tr) > 2:
        s = tr.replace('\n',' ')[:80]
        print(f"  ⚠️  {tn}: {s}")
    else:
        print(f"  ❓ {tn}")

# DNS
dns = r("cat /etc/resolv.conf 2>/dev/null")
print(f"\n  DNS配置:\n{dns}")

# 路由
rt = r("ip route show 2>/dev/null | head -5")
print(f"\n  路由表:\n{rt}")

# ===== 磁盘 =====
print("\n[磁盘配置]")
blk = r("lsblk -d -o NAME,SIZE,TYPE,MOUNTPOINT,MODEL,ROTA 2>/dev/null")
print(f"{blk}\n")

df = r("df -hT 2>/dev/null")
print(f"分区使用:\n{df}")

# IO测试
print("[IO性能测试]")
wr = r("dd if=/dev/zero of=/tmp/io_test bs=1M count=1024 conv=fdatasync 2>&1 | tail -1", timeout=60)
rd = r("dd if=/tmp/io_test of=/dev/null bs=1M 2>&1 | tail -1", timeout=30)
r("rm -f /tmp/io_test")
print(f"  写入(1GB): {wr}")
print(f"  读取(1GB): {rd}")

# DATA_ROOT 分区详情
data_du = r("du -sh DATA_ROOT/* 2>/dev/null | sort -rh | head -15", timeout=30)
if data_du:
    print(f"\n  DATA_ROOT 目录:")
    for line in data_du.split('\n'):
        if line.strip(): print(f"    {line}")

# 根目录大项
root_du = r("du -sh /* 2>/dev/null | sort -rh | head -12", timeout=30)
if root_du:
    print(f"\n  根目录:")
    for line in root_du.split('\n'):
        if line.strip(): print(f"    {line}")

# ===== 系统 =====
print("\n[系统信息]")
print(f"  主机名: {r('hostname')}")
print(f"  系统: {r('uname -sr')}")
cpu = r("cat /proc/cpuinfo | grep 'model name' | head -1 | cut -d: -f2 | xargs")
print(f"  CPU: {cpu} x {r('nproc')}核")
mem = r("free -h | head -2")
print(f"  内存:\n{mem}")
print(f"  负载: {r('uptime')}")

# 工具
tools_out = r("which wget curl git python3 pip3 aria2c 2>/dev/null; python3 --version 2>/dev/null; wget --version 2>/dev/null | head -1; curl --version 2>/dev/null | head -1")
print(f"\n  可用工具:\n{tools_out}")

ssh.close()
print("\n" + "=" * 65)
print("✅ 检测完成!")
