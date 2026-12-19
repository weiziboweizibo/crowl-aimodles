import paramiko
import time

print("=" * 65)
print("REDACTED_GPU_HOST 完整检测 - " + time.strftime('%H:%M:%S'))
print("=" * 65)

t = paramiko.Transport(('REDACTED_GPU_HOST', 22))
t.connect(username='REDACTED_USER')
print("✅ 连接成功!")

def r(cmd, timeout=60):
    try:
        ch = t.open_session()
        ch.settimeout(timeout)
        ch.exec_command(cmd)
        out = b''
        while True:
            if ch.recv_ready():
                out += ch.recv(4096)
            if ch.exit_status_ready():
                break
            time.sleep(0.5)
        return out.decode('utf-8', errors='replace').strip()
    except Exception as ex:
        return f"ERR: {ex}"

# ===== 系统 =====
print("\n[1] 系统信息:")
print(f"   主机: {r('hostname')}")
print(f"   OS: {r('uname -sr')}")
cpu = r("grep 'model name' /proc/cpuinfo | head -1 | cut -d: -f2 | xargs")
print(f"   CPU: {cpu} x {r('nproc')}核")
mem = r("free -h")
print(f"{mem}")
print(f"   负载: {r('uptime')}")

# ===== 网络 =====
print("\n[2] 网络配置:")
ips = r("ip -4 addr show | grep 'inet ' | grep -v 127.0.0.1")
for line in ips.split('\n'):
    if line.strip(): print(f"   {line.strip()}")

gw = r("ip route get 8.8.8.8 | awk '{print $3; exit}' 2>/dev/null || ip route | grep default")
if gw: print(f"   网关: {gw.strip()}")
dns = r("cat /etc/resolv.conf 2>/dev/null | grep nameserver")
for line in dns.split('\n'):
    if line.strip(): print(f"   {line.strip()}")

print("\n[3] 网络连通性:")
for tn, tc in [
    ("网关(.1)", "ping -c2 -W2 REDACTED_GATEWAY"),
    ("NAS(.7)", "ping -c2 -W2 REDACTED_NAS_HOST"),
    ("223 DNS", "ping -c2 -W3 223.5.5.5"),
    ("8.8.8.8", "ping -c2 -W3 8.8.8.8"),
    ("GitHub", "curl -sI --connect-timeout8 https://github.com | head-1"),
    ("HF-Mirror", "curl -sI --connect-timeout8 https://hf-mirror.com | head-1"),
    ("GCS", "curl -sI --connect-timeout8 https://storage.googleapis.com | head-1"),
    ("OpenSLR", "curl -sI --connect-timeout8 https://www.openslr.org | head-1"),
    ("S3 AWS", "curl -sI --connect-timeout8 https://s3.amazonaws.com | head-1"),
]:
    tr = r(tc, 18)
    if any(k in tr for k in ['bytes from','0% packet loss','200 OK','HTTP/1.1']):
        print(f"   ✅ {tn}")
    elif any(k in tr.lower() for k in ['timed out','100% loss','refused']):
        print(f"   ❌ {tn}: 不通")
    else:
        s = tr.replace('\n',' ')[:70]
        print(f"   ❓ {tn}: {s}")

# 网速
s1 = r("cat /proc/net/dev | head -3 | tail -1")
time.sleep(3)
s2 = r("cat /proc/net/dev | head -3 | tail -1")
try:
    p1,p2=s1.split(),s2.split()
    sp=(int(p2[1])-int(p1[1]))//3; rx=(int(p2[2])-int(p1[2]))//3
    if sp>1024 or rx>1024:
        su=f"{sp/1048576:.1f}MB/s" if sp>1048576 else f"{sp/1024:.1f}KB/s"
        ru=f"{rx/1048576:.1f}MB/s" if rx>1048576 else f"{rx/1024:.1f}KB/s"
        print(f"\n   网速: ⬆{su}  ⬇{ru}")
except: pass

# ===== 磁盘 =====
print("\n[4] 磁盘设备:")
blk = r("lsblk -d -o NAME,SIZE,TYPE,MOUNTPOINT,MODEL,ROTA")
for line in blk.split('\n'):
    if line.strip(): print(f"      {line}")

print("\n[5] 分区使用率:")
df = r("df -hT")
for line in df.split('\n'):
    if line.strip(): print(f"      {line}")

# IO测试
print("\n[6] IO性能(1GB):")
wr = r("dd if=/dev/zero of=/tmp/io_test bs=64K count=16384 conv=fdatasync 2>&1 | tail -1", 90)
rd = r("dd if=/tmp/io_test of=/dev/null bs=64K 2>&1 | tail -1", 45)
r("rm -f /tmp/io_test")
print(f"   写入: {wr}")
print(f"   读取: {rd}")

# 目录占用
print("\n[7] 目录占用 TOP15:")
du = r("du -sh /* 2>/dev/null | sort -rh | head -15", 30)
for line in du.split('\n'):
    if line.strip(): print(f"      {line}")

data_du = r("du -sh DATA_ROOT/* 2>/dev/null | sort -rh | head -12", 30)
if data_du.strip():
    print("   /data目录:")
    for line in data_du.split('\n'):
        if line.strip(): print(f"      {line}")

# 工具
print("\n[8] 工具与版本:")
tools = r("which wget curl git python3 pip3 aria2c htop tmux 2>/dev/null && python3 --version 2>/dev/null && wget --version 2>/dev/null|head-1 && curl --version 2>/dev/null|head-1 && git --version 2>/dev/null")
print(tools)

# 端口监听
print("\n[9] 监听端口:")
ports = r("ss -tlnp 2>/dev/null | head -20 || netstat -tlnp 2>/dev/null | head -20")
for line in ports.split('\n')[:15]:
    if line.strip(): print(f"      {line}")

t.close()
print("\n" + "="*65)
print("✅ 检测完成!")
