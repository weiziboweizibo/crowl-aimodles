import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())

print("=" * 65)
print("REDACTED_GPU_HOST 完整检测 - " + time.strftime('%H:%M:%S'))
print("主机: REDACTED_HOSTNAME | REDACTED_USER")
print("=" * 65)

# 尝试多种方式连接
connected = False
for attempt in range(3):
    try:
        ssh.connect('REDACTED_GPU_HOST', username='REDACTED_USER', password='', timeout=20,
                   allow_agent=False, look_for_keys=False)
        connected = True
        print(f"\n✅ 连接成功! (尝试 #{attempt+1})")
        break
    except paramiko.AuthenticationException:
        time.sleep(5)
    except Exception as e:
        print(f"   错误: {e}")
        time.sleep(5)

if not connected:
    # 尝试空密码的不同方式
    try:
        t = paramiko.Transport(('REDACTED_GPU_HOST', 22))
        t.start_client()
        
        def handler(title, instructions, prompt_list):
            return ['']
        
        t.auth_interactive('root', handler)
        print("\n✅ 通过交互式认证连接成功!")
    except Exception as e2:
        print(f"\n❌ 所有方式失败: {e2}")
        exit(1)

def r(cmd, timeout=60):
    try:
        i, o, e = ssh.exec_command(cmd, timeout=timeout)
        return o.read().decode('utf-8', errors='replace').strip()
    except Exception as ex:
        return f"ERR: {ex}"

# ===== 系统基础信息 =====
print("\n[1] 系统基础信息:")
print(f"   主机名: {r('hostname')}")
print(f"   系统: {r('uname -sr')}")
cpu_model = r("grep 'model name' /proc/cpuinfo | head -1 | cut -d: -f2 | xargs")
print(f"   CPU: {cpu_model}")
print(f"   核心数: {r('nproc')}")
mem = r("free -h | head -4")
print(f"   内存:\n{mem}")
uptime = r("uptime")
print(f"   负载/运行时间: {uptime}")

# ===== 网络配置 =====
print("\n[2] 网络配置:")

# IP地址
ips = r("ip -4 addr show | grep 'inet ' | grep -v 127.0.0.1")
if ips:
    for line in ips.split('\n'):
        if line.strip(): print(f"   {line.strip()}")

# 网关和DNS
gateway = r("ip route get 8.8.8.8 | awk '{print $3; exit}' 2>/dev/null || ip route | grep default")
if gateway: print(f"   默认网关: {gateway.strip()}")

dns = r("cat /etc/resolv.conf 2>/dev/null | grep nameserver")
if dns:
    for line in dns.split('\n'):
        if line.strip(): print(f"   {line.strip()}")

# DNS解析测试
dns_tests = [
    ("github.com", "nslookup github.com 2>&1 | head -6"),
    ("hf-mirror.com", "nslookup hf-mirror.com 2>&1 | head -6"),
]
for name, cmd in dns_tests:
    out = r(cmd, 10)
    if "Address" in out or "name =" in out.lower():
        print(f"   ✅ DNS解析 {name}: OK")
    else:
        short = out.replace('\n',' ')[:80]
        print(f"   ❓ DNS {name}: {short}")

# ===== 网络连通性详细测试 =====
print("\n[3] 网络连通性:")

net_results = {}
tests = [
    ("网关(.1)", "ping -c 2 -W 2 REDACTED_GATEWAY"),
    ("NAS(.7)", "ping -c 2 -W 2 REDACTED_NAS_HOST"),
    ("外网DNS(223)", "ping -c 2 -W 3 223.5.5.5"),
    ("外网DNS(114)", "ping -c 2 -W 3 114.114.114.114"),
    ("GitHub", "curl -sI --connect-timeout 8 https://github.com 2>&1 | head -2"),
    ("HF-Mirror", "curl -sI --connect-timeout 8 https://hf-mirror.com 2>&1 | head -2"),
    ("HuggingFace", "curl -sI --connect-timeout 8 https://huggingface.co 2>&1 | head -2"),
    ("GoogleStorage", "curl -sI --connect-timeout 8 https://storage.googleapis.com 2>&1 | head -2"),
    ("OpenSLR", "curl -sI --connect-timeout 8 https://www.openslr.org 2>&1 | head -2"),
    ("S3 AWS", "curl -sI --connect-timeout 8 https://s3.amazonaws.com 2>&1 | head -2"),
    ("PyPI", "curl -sI --connect-timeout 8 https://pypi.org 2>&1 | head -2"),
    ("Google", "ping -c 2 -W 3 8.8.8.8"),
]

for tname, tcmd in tests:
    tout = r(tcmd, timeout=18)
    if any(k in tout for k in ['bytes from', '0% packet loss', '200 OK', 'HTTP/1.1 200', 'HTTP/1.1 301', 'HTTP/1.1 302', 'Connected to']):
        net_results[tname] = "OK"
        print(f"   ✅ {tname}")
    elif any(k in tout.lower() for k in ['timed out', '100% packet loss', 'unreachable']):
        net_results[tname] = "FAIL"
        print(f"   ❌ {tname}: 不通")
    elif 'connection refused' in tout.lower():
        net_results[tname] = "REFUSED"
        print(f"   ❌ {tname}: 被拒绝")
    elif 'Name or service' in tout:
        net_results[tname] = "DNS_FAIL"
        print(f"   ❌ {tname}: DNS失败")
    else:
        short = tout.replace('\n', ' ')[:70]
        status = "OK" if any(k in tout for k in ['Connected', 'HTTP/', 'Address:', 'Server:']) else "UNKNOWN"
        net_results[tname] = status
        mark = "✅" if status == "OK" else ("⚠️" if tout else "❓")
        print(f"   {mark} {tname}: {short}")

# 网速采样
s1 = r("cat /proc/net/dev | head -3 | tail -1")
time.sleep(3)
s2 = r("cat /proc/net/dev | head -3 | tail -1")
try:
    p1, p2 = s1.split(), s2.split()
    sp = (int(p2[1]) - int(p1[1])) // 3
    rx = (int(p2[2]) - int(p1[2])) // 3
    if sp > 1024 or rx > 1024:
        su = f"{sp/1048576:.1f}MB/s" if sp > 1048576 else f"{sp/1024:.1f}KB/s"
        ru = f"{rx/1048576:.1f}MB/s" if rx > 1048576 else f"{rx/1024:.1f}KB/s"
        print(f"\n   当前网速: ⬆{su}  ⬇{ru}")
except:
    pass

# ===== 磁盘配置 =====
print("\n[4] 磁盘配置:")

# 物理设备
blk = r("lsblk -d -o NAME,SIZE,TYPE,MOUNTPOINT,MODEL,SERIAL,ROTA 2>/dev/null || lsblk -d -o NAME,SIZE,TYPE,MOUNTPOINT,MODEL 2>/dev/null")
if blk:
    print("   物理设备:")
    for line in blk.split('\n'):
        if line.strip(): print(f"      {line}")

# 分区详情
df = r("df -hT 2>/dev/null")
if df:
    print("\n   分区使用情况:")
    for line in df.split('\n'):
        if line.strip(): print(f"      {line}")

# LVM/RAID信息
lvm = r("lvs --noheadings -o LV_NAME,VG_NAME,SIZE,PATH 2>/dev/null | head -10")
if lvm and lvm.strip():
    print("\n   LVM逻辑卷:")
    for line in lvm.split('\n'):
        if line.strip(): print(f"      {line}")

mdstat = r("cat /proc/mdstat 2>/dev/null | head -10")
if mdstat and 'md' in mdstat:
    print("\n   RAID状态:")
    for line in mdstat.split('\n')[:8]:
        if line.strip(): print(f"      {line}")

# NVMe设备详情
nvme = r("ls /sys/class/nvme/ 2>/dev/null; cat /sys/class/nvme/*/model 2>/dev/null; nvme list 2>/dev/null | head -10")
if nvme:
    print("\n   NVMe设备:")
    for line in nvme.split('\n')[:6]:
        if line.strip(): print(f"      {line}")

# ===== IO性能测试 =====
print("\n[5] 磁盘IO性能测试:")

# 根分区(/)
wr_root = r("dd if=/dev/zero of=/REDACTED_HOME/io_test bs=64K count=16384 conv=fdatasync 2>&1 | tail -1", timeout=90)
rd_root = r("dd if=/REDACTED_HOME/io_test of=/dev/null bs=64K 2>&1 | tail -1", timeout=45)
r("rm -f /REDACTED_HOME/io_test 2>/dev/null")
print(f"   [根分区] 写入: {wr_root}")
print(f"   [根分区] 读取: {rd_root}")

# DATA_ROOT 分区 (如果有)
data_check = r("mountpoint -q DATA_ROOT && echo MOUNTED || echo NOT_MOUNTED")
if "MOUNTED" in data_check:
    wr_data = r("dd if=/dev/zero of=DATA_ROOT/io_test bs=64K count=16384 conv=fdatasync 2>&1 | tail -1", timeout=90)
    rd_data = r("dd if=DATA_ROOT/io_test of=/dev/null bs=64K 2>&1 | tail -1", timeout=45)
    r("rm -f DATA_ROOT/io_test 2>/dev/null")
    print(f"   [/data分区] 写入: {wr_data}")
    print(f"   [/data分区] 读取: {rd_data}")

# ===== 目录使用量 =====
print("\n[6] 主要目录使用量:")

# 根目录TOP15
root_du = r("du -sh /* 2>/dev/null | sort -rh | head -15", timeout=30)
if root_du:
    print("   / 根目录 TOP15:")
    for line in root_du.split('\n'):
        if line.strip(): print(f"      {line}")

# /data目录 (如果存在且大)
data_du = r("du -sh DATA_ROOT/* 2>/dev/null | sort -rh | head -15", timeout=30)
if data_du and data_du.strip() != "":
    print("\n   DATA_ROOT 目录 TOP15:")
    for line in data_du.split('\n'):
        if line.strip(): print(f"      {line}")

# ===== 已安装工具 =====
print("\n[7] 已安装工具与版本:")
tools_info = r("""
echo "--- 基础工具 ---"
which wget curl git rsync aria2c htop tmux screen vim nano 2>/dev/null
echo "--- Python ---"
which python3 python pip3 2>/dev/null
python3 --version 2>/dev/null
pip3 --version 2>/dev/null
pip3 list 2>/dev/null | head -20
echo "--- 版本详情 ---"
wget --version 2>/dev/null | head -1
curl --version 2>/dev/null | head -1
git --version 2>/dev/null
rsync --version 2>/dev/null | head -1
aria2c --version 2>/dev/null | head -1
""", timeout=20)
print(tools_info)

# ===== 防火墙 =====
print("\n[8] 防火墙状态:")
fw = r("iptables -L -n 2>/dev/null | head -20 || nft list ruleset 2>/dev/null | head -20 || ufw status verbose 2>/dev/null | head -20 || echo 'no firewall tool found'")
if fw and "no firewall" not in fw:
    for line in fw.split('\n')[:12]:
        if line.strip(): print(f"      {line}")
else:
    print(f"   {fw}")

# ===== 端口监听 =====
print("\n[9] 监听端口:")
ports = r("ss -tlnp 2>/dev/null | head -25 || netstat -tlnp 2>/dev/null | head -25")
if ports:
    for line in ports.split('\n')[:20]:
        if line.strip(): print(f"      {line}")

ssh.close()

# ===== 汇总 =====
ok_count = sum(1 for v in net_results.values() if v == "OK")
total_net = len(net_results)

print("\n" + "=" * 65)
print("检测结果汇总")
print("=" * 65)
print(f"\n  主机: REDACTED_HOSTNAME (REDACTED_GPU_HOST)")
print(f"  网络: {ok_count}/{total_net} 外部目标可达")
for tn, ts in net_results.items():
    mark = "✅" if ts == "OK" else ("❌" if ts == "FAIL" else "⚠️")
    print(f"    {mark} {tn}")
print(f"\n  SSH: ✅ 可用 (root)")
print(f"\n✅ 检测完成!")
