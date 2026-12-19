import paramiko
import socket
import time

print("=" * 60)
print("诊断 REDACTED_GPU_HOST 连接问题")
print(time.strftime('%H:%M:%S'))
print("=" * 60)

# 1. 基本网络可达性
print("\n[1] 网络层测试:")
try:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(5)
    result = sock.connect_ex(('REDACTED_GPU_HOST', 22))
    if result == 0:
        print(f"   ✅ REDACTED_GPU_HOST:22 (SSH端口) 开放!")
    else:
        print(f"   ❌ REDACTED_GPU_HOST:22 端口关闭或被过滤 (error={result})")
    sock.close()
except Exception as e:
    print(f"   ❌ 连接异常: {e}")

# 2. Ping test
import subprocess
ping = subprocess.run(['ping', '-c', '3', '-W', '2', 'REDACTED_GPU_HOST'], capture_output=True, text=True, timeout=10)
if ping.returncode == 0:
    print(f"   ✅ Ping通:")
    for line in ping.stdout.split('\n'):
        if line.strip(): print(f"      {line}")
else:
    print(f"   ❌ Ping不通: {ping.stdout[-100:] if ping.stdout else ''}")
    print(f"      stderr: {ping.stderr[:100] if ping.stderr else ''}")

# 3. 尝试多种认证方式
print("\n[2] 尝试多种SSH登录方式:")

auth_methods = [
    ("REDACTED_USER/REDACTED_PASSWORD", {"username":"REDACTED_USER","password":"REDACTED_PASSWORD"}),
    ("REDACTED_USER/空密码",       {"username":"REDACTED_USER",    "password":""}),
    ("root/REDACTED_PASSWORD",    {"username":"REDACTED_USER",    "password":"REDACTED_PASSWORD"}),
    ("REDACTED_USER/REDACTED_PASSWORD",   {"username":"REDACTED_USER",   "password":"REDACTED_PASSWORD"}),
    ("REDACTED_USER/空密码",      {"username":"REDACTED_USER",   "password":""}),
]

for name, kwargs in auth_methods:
    try:
        s = paramiko.SSHClient()
        s.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        s.connect('REDACTED_GPU_HOST', timeout=8, **kwargs)
        print(f"   ✅ {name}: 登录成功!")
        
        # 如果成功，执行基本检测
        def r(cmd, t=10):
            i,o,e = s.exec_command(cmd, timeout=t)
            return o.read().decode('utf-8','replace').strip()
        
        hostname = r("hostname",5)
        uname = r("uname -sr",5)
        cpu = r("nproc",5)
        mem = r("free -h | head -2",5)
        df = r("df -hT",10)
        ips = r("ip -4 addr show | grep inet | grep -v 127.0.0.1",5)
        
        print(f"\n   === {hostname} 基本信息 ===")
        print(f"   系统: {uname}")
        print(f"   CPU核心: {cpu}")
        print(f"   内存:\n{mem}")
        print(f"\n   网络IP:\n{ips}")
        print(f"\n   磁盘:\n{df}")
        
        # 网络连通性
        print(f"\n   网络测试:")
        net_tests = [
            ("网关", "ping -c1 -W2 REDACTED_GATEWAY"),
            ("外网(8.8.8.8)", "ping -c1 -W3 8.8.8.8"),
            ("GitHub", "curl -sI --connect-timeout4 https://github.com|head-1"),
            ("HF-Mirror", "curl -sI --connect-timeout4 https://hf-mirror.com|head-1"),
            ("GCS", "curl -sI --connect-timeout4 https://storage.googleapis.com|head-1"),
            ("OpenSLR", "curl -sI --connect-timeout4 https://www.openslr.org|head-1"),
            ("NAS(.7)", "ping -c1 -W2 REDACTED_NAS_HOST"),
        ]
        for tn,tc in net_tests:
            tr = r(tc,12)
            if 'bytes from' in tr or '200' in tr or '301' in tr or '302' in tr or 'HTTP' in tr:
                print(f"      ✅ {tn}")
            elif any(k in tr.lower() for k in ['timed out','loss','refused']):
                print(f"      ❌ {tn}: {tr[:50]}")
            else:
                print(f"      ❓ {tn}: {tr[:50]}")
        
        s.close()
        break
        
    except paramiko.AuthenticationException:
        print(f"   ❌ {name}: 认证失败")
    except paramiko.SSHException as e:
        err = str(e)[:60]
        print(f"   ⚠️  {name}: SSH错误 - {err}")
    except socket.timeout:
        print(f"   ⏱️  {name}: 超时")
    except Exception as e:
        print(f"   ❓ {name}: {type(e).__name__} - {str(e)[:40]}")

print("\n" + "=" * 60)
