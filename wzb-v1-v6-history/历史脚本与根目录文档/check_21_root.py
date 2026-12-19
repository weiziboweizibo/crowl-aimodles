import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())

print("=" * 60)
print("连接 REDACTED_GPU_HOST (root) 检测网络和硬盘配置")
print(time.strftime('%Y-%m-%d %H:%M:%S'))
print("=" * 60)

try:
    ssh.connect('REDACTED_GPU_HOST', username='REDACTED_USER', password='', timeout=15, allow_agent=False, look_for_keys=False)
    print("\n✅ SSH连接成功! (root)")
    
    def r(cmd, timeout=30):
        try:
            i, o, e = ssh.exec_command(cmd, timeout=timeout)
            return o.read().decode('utf-8', errors='replace').strip()
        except Exception as ex:
            return f"ERR: {ex}"
    
    # ===== 系统信息 =====
    print("\n[1] 系统信息:")
    print(f"   主机名: {r('hostname')}")
    print(f"   系统: {r('uname -sr')}")
    cpu_model = r("cat /proc/cpuinfo | grep 'model name' | head -1 | cut -d: -f2 | xargs")
    print(f"   CPU: {cpu_model}")
    cpu_cores = r("nproc")
    print(f"   核心数: {cpu_cores}")
    
    mem_info = r("free -h | head -3")
    print(f"   内存:\n{mem_info}")
    
    # ===== 网络配置 =====
    print("\n[2] 网络配置:")
    
    ips = r("ip -4 addr show | grep inet | grep -v 127.0.0.1")
    if ips:
        for line in ips.split('\n'):
            if line.strip():
                print(f"   {line.strip()}")
    
    gateway = r("ip route get 8.8.8.8 | awk '{print $3; exit}' 2>/dev/null || ip route | grep default")
    if gateway:
        print(f"   默认网关: {gateway}")
    
    dns = r("cat /etc/resolv.conf 2>/dev/null | grep nameserver")
    if dns:
        print(f"   DNS: {dns.replace('nameserver','').strip()}")
    
    # ===== 网络连通性 =====
    print("\n[3] 网络连通性:")
    
    tests = [
        ("本地回环", "ping -c 2 -W 2 127.0.0.1"),
        ("网关", f"ping -c 2 -W 3 {gateway.split()[-1] if gateway else 'REDACTED_GATEWAY'}"),
        ("8.8.8.8", "ping -c 2 -W 3 8.8.8.8"),
        ("223.5.5.5", "ping -c 2 -W 3 223.5.5.5"),
        ("GitHub", "curl -sI --connect-timeout 5 https://github.com 2>&1 | head -2"),
        ("HF-Mirror", "curl -sI --connect-timeout 5 https://hf-mirror.com 2>&1 | head -2"),
        ("Google Storage", "curl -sI --connect-timeout 5 https://storage.googleapis.com 2>&1 | head -2"),
        ("OpenSLR", "curl -sI --connect-timeout 5 https://www.openslr.org 2>&1 | head -2"),
        ("S3 AWS", "curl -sI --connect-timeout 5 https://s3.amazonaws.com 2>&1 | head -2"),
        ("NAS(.7)", "ping -c 2 -W 3 REDACTED_NAS_HOST"),
    ]
    
    for tname, tcmd in tests:
        tout = r(tcmd, timeout=18)
        if "bytes from" in tout or "0% packet loss" in tout:
            lat = tout.split('time=')[-1].split()[0] if 'time=' in tout else ""
            print(f"   ✅ {tname}: 通 {lat}")
        elif any(k in tout for k in ['200','301','302','HTTP']):
            print(f"   ✅ {tname}: HTTP OK")
        elif any(k in tout.lower() for k in ['timed out','100% loss']):
            print(f"   ❌ {tname}: 不通/超时")
        elif "Connection refused" in tout:
            print(f"   ❌ {tname}: 被拒绝")
        elif "Name or service" in tout:
            print(f"   ❌ {tname}: DNS失败")
        else:
            short = tout.replace('\n',' ')[:70]
            mark = "⚠️" if tout and "ERR" not in tout else "❓"
            print(f"   {mark} {tname}: {short}")
    
    # 网速采样
    s1 = r("cat /proc/net/dev | head -3 | tail -1")
    time.sleep(3)
    s2 = r("cat /proc/net/dev | head -3 | tail -1")
    try:
        p1,p2=s1.split(),s2.split()
        sp=(int(p2[1])-int(p1[1]))//3
        rx=(int(p2[2])-int(p1[2]))//3
        if sp>1024 or rx>1024:
            su=f"{sp/1048576:.1f}MB/s" if sp>1048576 else f"{sp/1024:.1f}KB/s"
            ru=f"{rx/1048576:.1f}MB/s" if rx>1048576 else f"{rx/1024:.1f}KB/s"
            print(f"\n   当前网速: ⬆{su}  ⬇{ru}")
    except: pass
    
    # ===== 硬盘配置 =====
    print("\n[4] 硬盘配置:")
    
    # 物理磁盘
    blk = r("lsblk -d -o NAME,SIZE,TYPE,MODEL,SERIAL 2>/dev/null")
    if blk:
        print(f"   物理磁盘:")
        for line in blk.split('\n'):
            if line.strip(): print(f"      {line}")
    
    # 分区挂载
    df_out = r("df -hT 2>/dev/null")
    if df_out:
        print(f"\n   分区与挂载:")
        for line in df_out.split('\n'):
            if line.strip(): print(f"      {line}")
    
    # RAID状态
    mdstat = r("cat /proc/mdstat 2>/dev/null")
    if mdstat and 'md' in mdstat:
        lines = [l for l in mdstat.split('\n') if l.strip()]
        print(f"\n   RAID:")
        for l in lines[:6]: print(f"      {l}")
    
    # LVM
    lvs = r("lvs --noheadings -o LV_NAME,VG_NAME,SIZE,PATH 2>/dev/null")
    if lvs:
        print(f"\n   LVM逻辑卷:")
        for line in lvs.split('\n'):
            if line.strip(): print(f"      {line}")
    
    # IO性能
    print("\n[5] 磁盘IO测试(1GB):")
    wr = r("dd if=/dev/zero of=/tmp/io_test bs=1M count=1024 conv=fdatasync 2>&1 | tail -1", timeout=60)
    rd = r("dd if=/tmp/io_test of=/dev/null bs=1M 2>&1 | tail -1", timeout=30)
    print(f"   写入: {wr}")
    print(f"   读取: {rd}")
    r("rm -f /tmp/io_test 2>/dev/null")
    
    # 大目录
    print("\n[6] 根目录占用TOP15:")
    du_root = r("du -sh /* 2>/dev/null | sort -rh | head -15", timeout=30)
    if du_root:
        for line in du_root.split('\n'):
            if line.strip(): print(f"   {line}")
    
    # 系统负载
    print(f"\n[7] 系统: {r('uptime')}")

    ssh.close()
    print("\n" + "=" * 60)
    print("✅ 检测完成!")
    print("=" * 60)

except paramiko.AuthenticationException:
    print("\n❌ 认证失败! (REDACTED_USER无密码可能需要SSH key或不同配置)")
except paramiko.SSHException as e:
    print(f"\n❌ SSH错误: {e}")
except Exception as e:
    print(f"\n❌ 连接失败: {type(e).__name__}: {e}")
