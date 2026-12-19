import paramiko
import time

print("等待5秒后重试连接 REDACTED_GPU_HOST...")
time.sleep(5)

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())

for attempt in range(5):
    try:
        ssh.connect('REDACTED_GPU_HOST', username='REDACTED_USER', password='', timeout=20,
                   allow_agent=False, look_for_keys=False, compress=False)
        print(f"✅ 连接成功! (尝试 #{attempt+1})")
        break
    except paramiko.AuthenticationException:
        print(f"   认证失败 #{attempt+1}/5, 等待3秒...")
        time.sleep(3)
    except Exception as e:
        print(f"   错误: {e}, 等待3秒...")
        time.sleep(3)
else:
    print("❌ 全部尝试失败")
    exit(1)

def r(cmd, timeout=60):
    try:
        i,o,e = ssh.exec_command(cmd, timeout=timeout)
        return o.read().decode('utf-8','replace').strip()
    except Exception as ex:
        return f"ERR: {ex}"

print("\n" + "="*65)
print("REDACTED_GPU_HOST 检测报告 - " + time.strftime('%H:%M:%S'))
print("="*65)

# 网络
print("\n--- 网络连通性 ---")
for tn, tc in [
    ("网关", "ping -c2 -W2 REDACTED_GATEWAY | tail -1"),
    ("NAS(.7)", "ping -c2 -W2 REDACTED_NAS_HOST | tail -1"),
    ("223.5.5.5", "ping -c2 -W3 223.5.5.5 | tail -1"),
    ("GitHub", "curl -sI --connect-timeout8 https://github.com | head -1"),
    ("HF-Mirror", "curl -sI --connect-timeout8 https://hf-mirror.com | head -1"),
    ("GCS", "curl -sI --connect-timeout8 https://storage.googleapis.com | head -1"),
    ("OpenSLR", "curl -sI --connect-timeout8 https://www.openslr.org | head -1"),
]:
    tr = r(tc, 18)
    if any(k in tr for k in ['bytes from','0% packet','200 OK','HTTP/1.1']):
        print(f"  ✅ {tn}")
    elif any(k in tr.lower() for k in ['timed out','100% loss','refused']):
        print(f"  ❌ {tn}")
    else:
        print(f"  ❓ {tn}: {tr[:70]}")

# DNS
dns = r("cat /etc/resolv.conf")
print(f"\n--- DNS ---\n{dns}")

# 路由
rt = r("ip route show")
print(f"\n--- 路由 ---\n{rt}")

# 磁盘
print("\n--- 磁盘设备 ---")
blk = r("lsblk -d -o NAME,SIZE,TYPE,MOUNTPOINT,MODEL")
print(blk)

print("\n--- 分区使用 ---")
df = r("df -hT")
print(df)

# IO测试
print("\n--- IO性能 ---")
wr = r("dd if=/dev/zero of=/tmp/io_test bs=64K count=16384 conv=fdatasync 2>&1 | tail -1", 60)
rd = r("dd if=/tmp/io_test of=/dev/null bs=64K 2>&1 | tail -1", 30)
r("rm -f /tmp/io_test")
print(f"  写入: {wr}")
print(f"  读取: {rd}")

# /data目录
data_du = r("du -sh DATA_ROOT/* 2>/dev/null | sort -rh | head -15", 30)
if data_du:
    print("\n--- DATA_ROOT 目录 ---")
    for line in data_du.split('\n'):
        if line.strip(): print(f"  {line}")

# 根目录
root_du = r("du -sh /* 2>/dev/null | sort -rh | head -12", 30)
if root_du:
    print("\n--- 根目录TOP12 ---")
    for line in root_du.split('\n'):
        if line.strip(): print(f"  {line}")

# 系统
print("\n--- 系统 ---")
print(f"  主机: {r('hostname')}")
print(f"  OS: {r('uname -sr')}")
cpu = r("cat /proc/cpuinfo | grep 'model name' | head -1 | cut -d: -f2 | xargs")
print(f"  CPU: {cpu} x {r('nproc')}核")
mem = r("free -h")
print(f"{mem}")
print(f"  负载: {r('uptime')}")

# 工具
t = r("which wget curl git python3 pip3 aria2c 2>/dev/null; python3 --version 2>/dev/null")
print(f"\n--- 工具 ---\n{t}")

ssh.close()
print("\n✅ 完成!")
