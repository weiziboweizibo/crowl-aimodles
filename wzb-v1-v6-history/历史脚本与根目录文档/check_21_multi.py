import paramiko
import socket as sockmod
import time

print("=" * 65)
print("REDACTED_GPU_HOST 多方式连接诊断 - " + time.strftime('%H:%M:%S'))
print("=" * 65)

# 先测试端口
try:
    s = sockmod.socket()
    s.settimeout(8)
    s.connect(('REDACTED_GPU_HOST', 22))
    banner = s.recv(4096).decode(errors='replace')
    print(f"\n端口22开放: {banner.strip()}")
    s.close()
except Exception as e:
    print(f"\n端口不可达: {e}")
    exit(1)

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())

# 方法A: password='' 空字符串
print("\n[A] password='' 空字符串:")
try:
    ssh.connect('REDACTED_GPU_HOST', username='REDACTED_USER', password='', timeout=20,
               allow_agent=False, look_for_keys=False)
    print("  ✅ 成功!")
    ok = True
except paramiko.AuthenticationException as ae:
    print(f"  ❌ 认证失败: {ae}")
    ok = False
except Exception as e:
    print(f"  ❌ 错误: {e}")
    ok = False

if not ok:
    # 方法B: password=None (不发送密码字段)
    print("\n[B] password=None:")
    try:
        t = paramiko.Transport(('REDACTED_GPU_HOST', 22))
        t.connect(username='REDACTED_USER', password=None, allow_agent=False, look_for_keys=False)
        print("  ✅ Transport成功!")
        # 打开channel执行命令
        chan = t.open_session()
        chan.exec_command('hostname; uname -a; free -h | head -3; df -h | head -8')
        import time as tm
        tm.sleep(2)
        out = chan.recv(4096).decode('utf-8','replace')
        print(f"  输出:\n{out[:600]}")
        t.close()
        ok = True
    except Exception as e:
        print(f"  ❌ 失败: {e}")

if not ok:
    # 方法C: 尝试键盘交互式认证
    print("\n[C] 键盘交互式认证(无密码):")
    try:
        t = paramiko.Transport(('REDACTED_GPU_HOST', 22))
        t.start_client()
        
        def handler(title, instructions, prompt_list):
            return ['']
        
        t.auth_interactive('root', handler)
        print("  ✅ 交互式认证成功!")
        chan = t.open_session()
        chan.exec_command('echo OK; hostname')
        time.sleep(2)
        out = chan.recv(4096).decode('utf-8','replace')
        print(f"  输出: {out[:300]}")
        t.close()
        ok = True
    except Exception as e:
        print(f"  ❌ 失败: {e}")

if not ok:
    # 方法D: 尝试其他用户名
    print("\n[D] 尝试其他用户名:")
    for user in ['REDACTED_USER', 'REDACTED_USER', 'ubuntu', 'centos']:
        try:
            ts = paramiko.Transport(('REDACTED_GPU_HOST', 22))
            ts.connect(username=user, password='', timeout=5, allow_agent=False, look_for_keys=False)
            print(f"  ✅ {user}: 成功!")
            ts.close()
            ok = True
            break
        except:
            pass
    if not ok:
        print("  全部失败")

if ok and 'ssh' in dir():
    # 执行完整检测
    def r(cmd, to=60):
        try:
            i,o,e = ssh.exec_command(cmd, timeout=to)
            return o.read().decode('utf-8','replace').strip()
        except Exception as ex:
            return f"ERR: {ex}"
    
    print("\n" + "="*65)
    print("完整检测报告")
    print("="*65)
    
    print("\n[网络]")
    for tn, tc in [
        ("网关", "ping -c2 -W2 REDACTED_GATEWAY | tail -1"),
        ("NAS(.7)", "ping -c2 -W2 REDACTED_NAS_HOST | tail -1"),
        ("DNS", "ping -c2 -W3 223.5.5.5 | tail -1"),
        ("GitHub", "curl -sI --connect-timeout8 https://github.com | head -1"),
        ("HF-Mirror", "curl -sI --connect-timeout8 https://hf-mirror.com | head -1"),
        ("GCS", "curl -sI --connect-timeout8 https://storage.googleapis.com | head -1"),
        ("OpenSLR", "curl -sI --connect-timeout8 https://www.openslr.org | head -1"),
    ]:
        tr = r(tc, 18)
        mark = "✅" if any(k in tr for k in ['bytes from','0% packet','200 OK','HTTP/1.1']) else ("❌" if any(k in tr.lower() for k in ['timed out','100% loss','refused']) else "❓")
        print(f"  {mark} {tn}")
    
    print("\n[磁盘]")
    print(r("lsblk -d -o NAME,SIZE,TYPE,MOUNTPOINT,MODEL"))
    print(r("df -hT"))
    
    wr = r("dd if=/dev/zero of=/tmp/io_test bs=64K count=16384 conv=fdatasync 2>&1 | tail -1", 90)
    rd = r("dd if=/tmp/io_test of=/dev/null bs=64K 2>&1 | tail -1", 45)
    r("rm -f /tmp/io_test")
    print(f"[IO] 写入:{wr} 读取:{rd}")
    
    du_data = r("du -sh DATA_ROOT/* 2>/dev/null | sort -rh | head -12", 30)
    if du_data:
        print("[/data目录]")
        for l in du_data.split('\n'):
            if l.strip(): print(f"  {l}")
    
    print(f"\n[系统] 主机={r('hostname')} OS={r('uname -sr')} CPU核数={r('nproc')}")
    print(r("free -h | head -3"))
    print(f"负载: {r('uptime')}")
    print(f"工具: {r('which wget curl git python3 pip3 2>/dev/null; python3 --version 2>/dev/null')}")
    
    ssh.close()

print("\n✅ 完成!")
