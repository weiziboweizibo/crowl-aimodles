import paramiko
import time

print("=" * 65)
print("REDACTED_GPU_HOST 检测 (GSSAPI修复) - " + time.strftime('%H:%M:%S'))
print("=" * 65)

# 创建Transport并手动处理GSSAPI
t = paramiko.Transport(('REDACTED_GPU_HOST', 22))
try:
    t.start_client()
    print("✅ Transport连接成功!")
except Exception as e:
    print(f"❌ Transport启动失败: {e}")
    exit(1)

# 尝试多种认证方法
auth_ok = False

# 方法1: password=None (none auth)
print("\n尝试 none 认证...")
try:
    t.auth_none('root')
    print("  ✅ none认证成功!")
    auth_ok = True
except Exception as e:
    print(f"  ❌: {e}")

if not auth_ok:
    # 方法2: password='' (empty string)
    print("尝试空密码...")
    try:
        t.auth_password('REDACTED_USER', '')
        print("  ✅ 空密码认证成功!")
        auth_ok = True
    except Exception as e:
        print(f"  ❌: {str(e)[:80]}")

if not auth_ok:
    # 方法3: 用SSHClient但禁用不需要的算法
    print("尝试SSHClient(禁用gssapi)...")
    s3 = paramiko.SSHClient()
    s3.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        s3.connect('REDACTED_GPU_HOST', username='REDACTED_USER', password='', timeout=20,
                   allow_agent=False, look_for_keys=False,
                   disabled_algorithms={'pubkeys': ['rsa-sha2-512-cert-v01@openssh.com'],
                                         'kex': ['ecdh-sha2-nistp256','ecdh-sha2-nistp384','ecdh-sha2-nistp521',
                                                'diffie-hellman-group14-sha1','diffie-hellman-group-exchange-sha256']})
        print("  ✅ SSHClient连接成功!")
        
        def r(cmd, to=60):
            i,o,e = s3.exec_command(cmd, timeout=to)
            return o.read().decode('utf-8','replace').strip()
        
        run_checks(r)
        s3.close()
        exit(0)
    except Exception as e:
        print(f"  ❌: {e}")

if not auth_ok:
    t.close()
    print("\n所有认证方式均失败")
    
    # 最后手段：用subprocess调用系统ssh
    print("\n尝试系统ssh命令...")
    import subprocess
    cmd = r'ssh -o StrictHostKeyChecking=no -o ConnectTimeout=15 -o BatchMode=yes REDACTED_USER@REDACTED_GPU_HOST "hostname && uname -a && free -h | head -4 && df -hT | head -12 && lsblk -d -o NAME,SIZE,TYPE,MOUNTPOINT,MODEL && ip -4 addr show | grep inet | grep -v 127 && which wget curl git python3 pip3 2>/dev/null && python3 --version 2>/dev/null"'
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30)
    if result.returncode == 0:
        print(f"\n✅ 系统ssh成功!\n{result.stdout[:1500]}")
    else:
        print(f"\n❌ 也失败: {result.stderr[:200]}")
    exit(1)

def run_checks(r_func):
    """执行完整检测"""
    
    print("\n[1] 系统信息:")
    print(f"   主机: {r_func('hostname')}")
    print(f"   OS: {r_func('uname -sr')}")
    cpu = r_func("grep 'model name' /proc/cpuinfo | head -1 | cut -d: -f2 | xargs")
    print(f"   CPU: {cpu} x {r_func('nproc')}核")
    mem = r_func("free -h | head -4")
    print(mem)
    print(f"   负载: {r_func('uptime')}")
    
    print("\n[2] 网络:")
    ips = r_func("ip -4 addr show | grep 'inet ' | grep -v 127.0.0.1")
    for line in ips.split('\n'):
        if line.strip(): print(f"   {line}")
    gw = r_func("ip route get 8.8.8.8 | awk '{print $3; exit}' 2>/dev/null")
    if gw: print(f"   网关: {gw.strip()}")
    dns = r_func("cat /etc/resolv.conf | grep nameserver")
    for line in dns.split('\n'):
        if line.strip(): print(f"   {line}")
    
    print("\n[3] 连通性:")
    for tn, tc in [
        ("网关(.1)", "ping -c2 -W2 REDACTED_GATEWAY"),
        ("NAS(.7)", "ping -c2 -W2 REDACTED_NAS_HOST"),
        ("223DNS", "ping -c2 -W3 223.5.5.5"),
        ("GitHub", "curl -sI --connect-timeout8 https://github.com | head-1"),
        ("HF-Mirror", "curl -sI --connect-timeout8 https://hf-mirror.com | head-1"),
        ("GCS", "curl -sI --connect-timeout8 https://storage.googleapis.com | head-1"),
        ("OpenSLR", "curl -sI --connect-timeout8 https://www.openslr.org | head-1"),
        ("S3 AWS", "curl -sI --connect-timeout8 https://s3.amazonaws.com | head-1"),
    ]:
        tr = r_func(tc, 18)
        if any(k in tr for k in ['bytes from','0% packet loss','200 OK','HTTP/1.1']):
            print(f"   ✅ {tn}")
        elif any(k in tr.lower() for k in ['timed out','100% loss','refused']):
            print(f"   ❌ {tn}:不通")
        else:
            print(f"   ❓ {tn}:{tr.replace(chr(10),' ')[:60]}")
    
    print("\n[4] 磁盘:")
    blk = r_func("lsblk -d -o NAME,SIZE,TYPE,MOUNTPOINT,MODEL,ROTA")
    for line in blk.split('\n'):
        if line.strip(): print(f"      {line}")
    
    df = r_func("df -hT")
    for line in df.split('\n'):
        if line.strip(): print(f"      {line}")
    
    print("\n[5] IO性能:")
    wr = r_func("dd if=/dev/zero of=/tmp/io_test bs=64K count=16384 conv=fdatasync 2>&1 | tail -1", 90)
    rd = r_func("dd if=/tmp/io_test of=/dev/null bs=64K 2>&1 | tail -1", 45)
    r_func("rm -f /tmp/io_test")
    print(f"   写入: {wr}")
    print(f"   读取: {rd}")
    
    print("\n[6] 目录占用:")
    du = r_func("du -sh /* 2>/dev/null | sort -rh | head -15", 30)
    for line in du.split('\n'):
        if line.strip(): print(f"      {line}")
    
    data_du = r_func("du -sh DATA_ROOT/* 2>/dev/null | sort -rh | head -12", 30)
    if data_du.strip():
        print("   DATA_ROOT:")
        for line in data_du.split('\n'):
            if line.strip(): print(f"      {line}")
    
    print("\n[7] 工具:")
    tools = r_func("which wget curl git python3 pip3 aria2c htop tmux 2>/dev/null; python3 --version 2>/dev/null; wget --version 2>/dev/null|head-1; curl --version 2>/dev/null|head-1")
    print(tools)
    
    print("\n[8] 监听端口:")
    ports = r_func("ss -tlnp 2>/dev/null | head-20 || netstat -tlnp 2>/dev/null | head-20")
    for line in ports.split('\n')[:15]:
        if line.strip(): print(f"      {line}")

# 如果到这里说明是Transport认证成功的，执行检测
if auth_ok:
    # 使用exec_command通过channel
    ch = t.open_session()
    
    all_cmds = """
hostname
uname -sr
grep 'model name' /proc/cpuinfo | head -1 | cut -d: -f2 | xargs
nproc
free -h | head -4
uptime
ip -4 addr show | grep 'inet ' | grep -v 127.0.0.1
ip route get 8.8.8.8 | awk '{print $3; exit}'
cat /etc/resolv.conf | grep nameserver
lsblk -d -o NAME,SIZE,TYPE,MOUNTPOINT,MODEL,ROTA
df -hT
which wget curl git python3 pip3 aria2c htop 2>/dev/null
python3 --version 2>/dev/null
wget --version 2>/dev/null|head-1
curl --version 2>/dev/null|head-1
ss -tlnp 2>/dev/null | head-20 || netstat -tlnp 2>/dev/null | head-20
du -sh /* 2>/dev/null | sort -rh | head-15
du -sh DATA_ROOT/* 2>/dev/null | sort -rh | head-12
"""
    ch.exec_command(all_cmds)
    
    import time as tm
    tm.sleep(15)
    
    output = b''
    while ch.recv_ready():
        output += ch.recv(4096)
        tm.sleep(0.5)
    
    text = output.decode('utf-8', errors='replace')
    sections = {
        '[1] 系统': ['主机:', 'OS:', 'CPU:', '', '负载:'],
        '[2] 网络': [],
        '[3] 连通性': [],
        '[4] 磁盘': [],
        '[5] IO': [],
        '[6] 目录': [],
        '[7] 工具': [],
        '[8] 端口': [],
    }
    
    print(text[:3000])

t.close()
print("\n✅ 完成!")
