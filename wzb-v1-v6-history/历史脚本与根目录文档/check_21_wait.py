import paramiko
import time

print("等待60秒后重试连接 REDACTED_GPU_HOST (root)...")
for i in range(60, 0, -10):
    print(f"  ... {i}秒")
    time.sleep(10)

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())

for attempt in range(3):
    try:
        ssh.connect('REDACTED_GPU_HOST', username='REDACTED_USER', password='', timeout=25,
                   allow_agent=False, look_for_keys=False)
        print(f"\n✅ 连接成功! (尝试 #{attempt+1})")
        break
    except paramiko.AuthenticationException:
        print(f"   认证失败 #{attempt+1}/3")
        if attempt < 2: time.sleep(10)
else:
    print("❌ 仍然失败")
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
print("\n[网络连通性]")
for tn, tc in [
    ("网关(.1)", "ping -c2 -W2 REDACTED_GATEWAY | tail -1"),
    ("NAS(.7)", "ping -c2 -W2 REDACTED_NAS_HOST | tail -1"),
    ("DNS(223)", "ping -c2 -W3 223.5.5.5 | tail -1"),
    ("GitHub", "curl -sI --connect-timeout8 https://github.com | head -1"),
    ("HF-Mirror", "curl -sI --connect-timeout8 https://hf-mirror.com | head -1"),
    ("GoogleStorage", "curl -sI --connect-timeout8 https://storage.googleapis.com | head -1"),
    ("OpenSLR", "curl -sI --connect-timeout8 https://www.openslr.org | head -1"),
    ("S3 AWS", "curl -sI --connect-timeout8 https://s3.amazonaws.com | head -1"),
]:
    tr = r(tc, 18)
    if any(k in tr for k in ['bytes from','0% packet','200 OK','HTTP/1.1','Connected']):
        print(f"  ✅ {tn}")
    elif any(k in tr.lower() for k in ['timed out','100% loss','refused']):
        print(f"  ❌ {tn}")
    else:
        s = tr.replace('\n',' ')[:70]
        print(f"  ❓ {tn}: {s}")

# DNS
dns = r("cat /etc/resolv.conf")
print(f"\n[DNS]\n{dns}")

# 路由
rt = r("ip route show")
print(f"\n[路由]\n{rt}")

# 磁盘设备
print("\n[磁盘设备]")
blk = r("lsblk -d -o NAME,SIZE,TYPE,MOUNTPOINT,MODEL,ROTA")
print(blk)

# 分区
print("\n[分区使用率]")
df = r("df -hT")
print(df)

# IO测试
print("\n[IO性能 - 1GB dd]")
wr = r("dd if=/dev/zero of=/tmp/io_test bs=64K count=16384 conv=fdatasync 2>&1 | tail -1", 90)
rd = r("dd if=/tmp/io_test of=/dev/null bs=64K 2>&1 | tail -1", 45)
r("rm -f /tmp/io_test")
print(f"  写入: {wr}")
print(f"  读取: {rd}")

# DATA_ROOT 目录
du_data = r("du -sh DATA_ROOT/* 2>/dev/null | sort -rh | head -15", 30)
if du_data:
    print("\n[DATA_ROOT 目录 TOP15]")
    for line in du_data.split('\n'):
        if line.strip(): print(f"  {line}")

# 根目录
du_root = r("du -sh /* 2=/dev/null | sort -rh | head -12", 30)
if du_root:
    print("\n[/ 根目录 TOP12]")
    for line in du_root.split('\n'):
        if line.strip(): print(f"  {line}")

# 系统
print("\n[系统信息]")
print(f"  主机名: {r('hostname')}")
print(f"  系统: {r('uname -sr')}")
cpu = r("grep 'model name' /proc/cpuinfo | head -1 | cut -d: -f2 | xargs")
print(f"  CPU: {cpu} x {r('nproc')}核")
mem = r("free -h")
print(mem)
print(f"  运行时间/负载: {r('uptime')}")

# 工具
tools = r("which wget curl git python3 pip3 aria2c htop 2>/dev/null; python3 --version 2>/dev/null; wget --version 2>/dev/null | head -1; curl --version 2>/dev/null | head -1")
print(f"\n[已安装工具]\n{tools}")

ssh.close()
print("\n" + "="*65)
print("✅ 检测完成!")
