import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())

print("=" * 60)
print("连接 REDACTED_GPU_HOST 检测网络和硬盘配置")
print(time.strftime('%Y-%m-%d %H:%M:%S'))
print("=" * 60)

try:
    ssh.connect('REDACTED_GPU_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)
    print("\n✅ SSH连接成功!")
    
    def r(cmd, timeout=30):
        try:
            i, o, e = ssh.exec_command(cmd, timeout=timeout)
            return o.read().decode('utf-8', errors='replace').strip()
        except Exception as ex:
            return f"ERR: {ex}"
    
    # ===== 系统信息 =====
    print("\n[1] 系统信息:")
    print(f"   主机名: {r('hostname')}")
    print(f"   系统: {r('uname -a')}")
    print(f"   CPU: {r("cat /proc/cpuinfo | grep 'model name' | head -1 | cut -d: -f2 | xargs")}")
    cpu_cores = r("nproc")
    print(f"   核心数: {cpu_cores}")
    mem_info = r("free -h | head -2")
    print(f"   内存:\n{mem_info}")
    
    # ===== 网络配置 =====
    print("\n[2] 网络配置:")
    
    # IP地址
    ips = r("ip addr show | grep 'inet ' | grep -v '127.0.0.1'")
    if ips:
        for line in ips.split('\n'):
            if line.strip():
                print(f"   {line.strip()}")
    
    # 网络接口
    interfaces = r("ls /sys/class/net/ | grep -v lo")
    print(f"\n   网络接口: {interfaces}")
    
    # DNS
    dns = r("cat /etc/resolv.conf | grep nameserver")
    if dns:
        print(f"   DNS服务器:")
        for line in dns.split('\n'):
            if line.strip():
                print(f"      {line.strip()}")
    
    # 网关
    gateway = r("ip route | grep default")
    if gateway:
        print(f"   默认网关: {gateway}")
    
    # 网络连通性测试
    print("\n[3] 网络连通性测试:")
    
    tests = [
        ("本地回环", "ping -c 2 -W 2 127.0.0.1"),
        ("网关(10.x)", "ping -c 2 -W 3 REDACTED_GATEWAY"),
        ("外网DNS", "ping -c 2 -W 3 8.8.8.8"),
        ("外网DNS(223)", "ping -c 2 -W 3 223.5.5.5"),
        ("GitHub", "curl -sI --connect-timeout 5 https://github.com 2>&1 | head -3"),
        ("HuggingFace", "curl -sI --connect-timeout 5 https://huggingface.co 2>&1 | head -3"),
        ("HF-Mirror", "curl -sI --connect-timeout 5 https://hf-mirror.com 2>&1 | head -3"),
        ("Google Storage", "curl -sI --connect-timeout 5 https://storage.googleapis.com 2>&1 | head -3"),
        ("OpenSLR", "curl -sI --connect-timeout 5 https://www.openslr.org 2>&1 | head -3"),
        ("S3(AWS)", "curl -sI --connect-timeout 5 https://s3.amazonaws.com 2>&1 | head -3"),
        ("目标NAS(.7)", "ping -c 2 -W 3 REDACTED_NAS_HOST"),
    ]
    
    for tname, tcmd in tests:
        tout = r(tcmd, timeout=15)
        if "PING" in tout or "bytes from" in tout:
            latency = tout.split('time=')[-1].split()[0] if 'time=' in tout else "?"
            print(f"   ✅ {tname}: 通 (延迟={latency})")
        elif "HTTP" in tout or "200" in tout or "301" in tout or "302" in tout:
            print(f"   ✅ {tname}: 可达 HTTP OK")
        elif "timed out" in tout.lower() or "100% packet loss" in tout:
            print(f"   ❌ {tname}: 超时/不通")
        elif "Connection refused" in tout:
            print(f"   ❌ {tname}: 连接被拒")
        elif "Name or service not known" in tout or "resolve host" in tout.lower():
            print(f"   ❌ {tname}: DNS解析失败")
        elif tout and "ERR" not in tout:
            short = tout.replace('\n',' ')[:80]
            status = "⚠️" if any(k in short for k in ['error','fail','refused']) else "✅"
            print(f"   {status} {tname}: {short}")
        else:
            print(f"   ❓ {tname}: 无响应")
    
    # 网速测试（简单采样）
    s1 = r("cat /proc/net/dev | head -3 | tail -1")
    time.sleep(3)
    s2 = r("cat /proc/net/dev | head -3 | tail -1")
    try:
        p1,p2=s1.split(),s2.split()
        sp=(int(p2[1])-int(p1[1]))//3
        rx=(int(p2[2])-int(p1[2]))//3
        if sp>1024 or rx>1024:
            sp_s = f"{sp/1048576:.1f}MB/s" if sp>1048576 else f"{sp/1024:.1f}KB/s"
            rx_s = f"{rx/1048576:.1f}MB/s" if rx>1048576 else f"{rx/1024:.1f}KB/s"
            print(f"\n   当前网速: ⬆️ 上传 {sp_s} | ⬇️ 下载 {rx_s}")
    except:
        pass
    
    # ===== 硬盘配置 =====
    print("\n[4] 硬盘配置:")
    
    # 所有磁盘
    disks = r("lsblk -d -o NAME,SIZE,TYPE,MOUNTPOINT,MODEL 2>/dev/null || fdisk -l 2>/dev/null | head -20")
    if disks:
        print(f"   物理磁盘:\n{disks}")
    
    # 分区详情
    partitions = r("df -hT 2>/dev/null")
    if partitions:
        print(f"\n   分区使用情况:")
        for line in partitions.split('\n'):
            if line.strip():
                print(f"      {line}")
    
    # RAID/LVM信息（如果是NAS）
    raid = r("cat /proc/mdstat 2>/dev/null | head -10")
    if raid and 'md' in raid:
        print(f"\n   RAID状态:\n{raid}")
    
    lvm = r("lvdisplay 2>/dev/null | head -20 || pvs 2>/dev/null")
    if lvm and 'LV' in lvm:
        print(f"\n   LVM逻辑卷:\n{lvm}")
    
    # IO性能测试（简单）
    print("\n[5] 磁盘IO测试(写入1GB临时文件):")
    io_test = r("dd if=/dev/zero of=/tmp/io_test bs=1M count=1024 conv=fdatasync 2>&1 | tail -1", timeout=60)
    if io_test:
        print(f"   写入速度: {io_test}")
    io_read = r("dd if=/tmp/io_test of=/dev/null bs=1M 2>&1 | tail -1", timeout=30)
    if io_read:
        print(f"   读取速度: {io_read}")
    r("rm -f /tmp/io_test 2>/dev/null")
    
    # 大目录统计
    print("\n[6] 主要目录大小:")
    big_dirs = r("""du -sh /* 2>/dev/null | sort -rh | head -15""")
    if big_dirs:
        for line in big_dirs.split('\n'):
            if line.strip():
                print(f"   {line}")
    
    # 运行时间与负载
    uptime = r("uptime")
    load = r("cat /proc/loadavg")
    print(f"\n[7] 系统负载:")
    print(f"   运行时间: {uptime}")
    print(f"   负载均值: {load}")
    
    ssh.close()
    print("\n" + "=" * 60)
    print("✅ 检测完成!")
    print("=" * 60)

except paramiko.AuthenticationException:
    print("\n❌ 认证失败! 用户名或密码错误")
except paramiko.SSHException as e:
    print(f"\n❌ SSH错误: {e}")
except socket.timeout:
    print("\n❌ 连接超时! 主机不可达或防火墙阻止")
except Exception as e:
    print(f"\n❌ 连接失败: {type(e).__name__}: {e}")
