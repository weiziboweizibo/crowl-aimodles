import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_GPU_HOST', username='REDACTED_USER', password='', timeout=15, allow_agent=False, look_for_keys=False)

def r(cmd, timeout=30):
    try:
        i, o, e = ssh.exec_command(cmd, timeout=timeout)
        return o.read().decode('utf-8', errors='replace').strip()
    except Exception as ex:
        return f"ERR: {ex}"

print("=" * 65)
print("REDACTED_GPU_HOST 深度检测 -", time.strftime('%H:%M:%S'))
print("主机: REDACTED_HOSTNAME | REDACTED_USER")
print("=" * 65)

# ===== 网络详细测试 =====
print("\n[1] 网络连通性(详细):")

net_tests = [
    ("Ping网关", "ping -c 2 -W 2 REDACTED_GATEWAY 2>&1"),
    ("Ping NAS(.7)", "ping -c 2 -W 2 REDACTED_NAS_HOST 2>&1"),
    ("Ping DNS(223)", "ping -c 2 -W 3 223.5.5.5 2>&1"),
    ("Ping DNS(114)", "ping -c 2 -W 3 114.114.114.114 2>&1"),
    ("DNS解析(github)", "nslookup github.com 2>&1 | head -6"),
    ("DNS解析(hf-mirror)", "nslookup hf-mirror.com 2>&1 | head -6"),
    ("DNS解析(google)", "nslookup google.com 2>&1 | head -6"),
    ("Curl GitHub", "curl -v --connect-timeout 8 https://github.com 2>&1 | grep -E '(Connected|HTTP|SSL|error|timed|refused)' | head -5"),
    ("Curl HF-Mirror", "curl -v --connect-timeout 8 https://hf-mirror.com 2>&1 | grep -E '(Connected|HTTP|SSL|error|timed|refused)' | head -5"),
    ("Curl GoogleStorage", "curl -v --connect-timeout 8 https://storage.googleapis.com 2>&1 | grep -E '(Connected|HTTP|SSL|error|timed|refused)' | head -5"),
    ("Curl OpenSLR", "curl -v --connect-timeout 8 https://www.openslr.org 2>&1 | grep -E '(Connected|HTTP|SSL|error|timed|refused)' | head -5"),
    ("Curl S3", "curl -v --connect-timeout 8 https://s3.amazonaws.com 2>&1 | grep -E '(Connected|HTTP|SSL|error|timed|refused)' | head -5"),
    ("Curl HuggingFace", "curl -v --connect-timeout 8 https://huggingface.co 2>&1 | grep -E '(Connected|HTTP|SSL|error|timed|refused)' | head -5"),
    ("Curl PyPI", "curl -v --connect-timeout 8 https://pypi.org 2>&1 | grep -E '(Connected|HTTP|SSL|error|timed|refused)' | head -5"),
]

for tname, tcmd in net_tests:
    tout = r(tcmd, timeout=20)
    if 'bytes from' in tout or '0% packet loss' in tout or '200 OK' in tout or '301' in tout or '302' in tout or 'HTTP/1.1 200' in tout or 'Connected to' in tout:
        print(f"   ✅ {tname}")
    elif any(k in tout.lower() for k in ['timed out','100% loss','no route','unreachable']):
        print(f"   ❌ {tname}: 不通")
    elif 'connection refused' in tout.lower():
        print(f"   ❌ {tname}: 被拒绝")
    elif 'name server' in tout.lower() and ('can\'t resolve' in tout.lower() or '** server can\'t find' in tout.lower()):
        print(f"   ❌ {tname}: DNS失败")
    elif tout and len(tout) > 3:
        short = tout.replace('\n',' ')[:90]
        mark = "✅" if any(k in tout for k in ['Connected','HTTP/','Address:']) else ("⚠️" if tout else "❓")
        print(f"   {mark} {tname}: {short}")
    else:
        print(f"   ❓ {tname}: (空响应)")

# 路由表
print("\n[2] 路由与接口:")
routes = r("ip route show")
if routes:
    for line in routes.split('\n')[:8]:
        if line.strip(): print(f"      {line}")

# 网络接口详情
iface = r("ip addr show eno1np0 2>/dev/null || ip link show 2>/dev/null | head -20")
if iface:
    print("\n   主网卡(eno1np0):")
    for line in iface.split('\n')[:8]:
        if line.strip(): print(f"      {line}")

# DNS配置
dns_conf = r("cat /etc/resolv.conf 2>/dev/null")
if dns_conf:
    print(f"\n   DNS配置:")
    for line in dns_conf.split('\n'):
        if line.strip(): print(f"      {line}")

# 防火墙
fw = r("iptables -L -n 2>/dev/null | head -15 || nft list ruleset 2>/dev/null | head -15 || echo 'no firewall tool'")
if fw and fw != "no firewall tool":
    print(f"\n   防火墙规则:")
    for line in fw.split('\n')[:10]:
        if line.strip(): print(f"      {line}")

# ===== 磁盘详细测试 =====
print("\n[3] 磁盘详细信息:")

# 物理设备
blk_detail = r("lsblk -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINT,MODEL,SERIAL,ROTA 2>/dev/null")
if blk_detail:
    print("   设备列表:")
    for line in blk_detail.split('\n'):
        if line.strip(): print(f"      {line}")

# NVMe详情 (看起来有NVMe SSD)
nvme0 = r("nvme list 2>/dev/null || cat /sys/class/nvme/nvme0/model 2>/dev/null; cat /sys/class/nvme/nvme0/serial 2>/dev/null; ls /sys/block/nvme* 2>/dev/null")
if nvme0:
    print(f"\n   NVMe设备:")
    for line in nvme0.split('\n'):
        if line.strip(): print(f"      {line}")

# 分区使用率（含inode）
df_detail = r("df -hTi 2>/dev/null | head -12")
if df_detail:
    print(f"\n   分区详情:")
    for line in df_detail.split('\n'):
        if line.strip(): print(f"      {line}")

# DATA_ROOT 分区特别关注 (1.9TB, only 8% used!)
data_info = r("du -sh DATA_ROOT/* 2>/dev/null | sort -rh | head -20", timeout=30)
if data_info:
    print(f"\n   DATA_ROOT 目录内容(TOP20):")
    for line in data_info.split('\n'):
        if line.strip(): print(f"      {line}")

# 根目录大项
root_info = r("du -sh /* 2>/dev/null | sort -rh | head -15", timeout=30)
if root_info:
    print(f"\n   / 根目录内容(TOP15):")
    for line in root_info.split('\n'):
        if line.strip(): print(f"      {line}")

# IO性能测试
print("\n[4] 磁盘IO性能测试:")

# 测试根分区(/ on rl-root, LVM)
wr_root = r("dd if=/dev/zero of=/REDACTED_HOME/io_test bs=64K count=16384 conv=fdatasync 2>&1 | tail -1", timeout=60)
rd_root = r("dd if=/REDACTED_HOME/io_test of=/dev/null bs=64K 2>&1 | tail -1", timeout=30)
r("rm -f /REDACTED_HOME/io_test 2>/dev/null")
print(f"   [根分区 LVM xfs 1.9T]:")
print(f"      写入(1GB): {wr_root}")
print(f"      读取(1GB): {rd_root}")

# 测试/data分区 (/dev/nvme0n1p2 ext4 1.9T)
wr_data = r("dd if=/dev/zero of=DATA_ROOT/io_test bs=64K count=16384 conv=fdatasync 2>&1 | tail -1", timeout=60)
rd_data = r("dd if=DATA_ROOT/io_test of=/dev/null bs=64K 2>&1 | tail -1", timeout=30)
r("rm -f DATA_ROOT/io_test 2>/dev/null")
print(f"   [DATA_ROOT NVMe ext4 1.9T]:")
print(f"      写入(1GB): {wr_data}")
print(f"      读取(1GB): {rd_data}")

# ===== 系统资源 =====
print("\n[5] 系统资源:")

# CPU详情
cpu_detail = r("lscpu | grep -E '(Model name|CPU\(s\)|Thread|Core|Socket|MHz|Cache|Architecture)'")
if cpu_detail:
    print("   CPU信息:")
    for line in cpu_detail.split('\n'):
        if line.strip(): print(f"      {line}")

# 内存详情
mem_full = r("free -h")
if mem_full:
    print(f"   内存:\n{mem_full}")

# 负载与进程
uptime_load = r("uptime")
top_procs = r("ps aux --sort=-%mem | head -8")
print(f"   负载: {uptime_load}")
print(f"   高内存进程:")
for line in top_procs.split('\n')[1:]:
    if line.strip():
        parts = line.split(None, 11)
        print(f"      PID={parts[1]} MEM={parts[5]} CPU={parts[2]} {' '.join(parts[10:])[:50]}")

# 已安装工具
tools = r("which wget curl git python3 pip3 aria2c htop tmux 2>/dev/null; python3 --version 2>/dev/null; pip3 --version 2>/dev/null")
if tools:
    print(f"\n[6] 可用工具:")
    for line in tools.split('\n'):
        if line.strip(): print(f"      {line}")

ssh.close()
print("\n" + "=" * 65)
print("✅ 深度检测完成!")
print("=" * 65)
