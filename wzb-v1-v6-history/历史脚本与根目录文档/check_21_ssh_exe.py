import subprocess
import time

print("=" * 65)
print("REDACTED_GPU_HOST 检测 (via ssh.exe) - " + time.strftime('%H:%M:%S'))
print("=" * 65)

# 使用Windows自带的OpenSSH客户端
cmd = r'''ssh -o StrictHostKeyChecking=no -o ConnectTimeout=15 REDACTED_USER@REDACTED_GPU_HOST "hostname && uname -a && grep 'model name' /proc/cpuinfo | head -1 && nproc && free -h | head -4 && uptime && echo '===NET===' && ip -4 addr show | grep 'inet ' | grep -v 127 && ip route | grep default && cat /etc/resolv.conf | grep nameserver && echo '===CONN===' && (ping -c2 -W2 REDACTED_GATEWAY | tail-1) && (ping -c2 -W2 REDACTED_NAS_HOST | tail-1) && (ping -c2 -W3 223.5.5.5 | tail-1) && (curl -sI --connect-timeout8 https://github.com 2>&1|head-1) && (curl -sI --connect-timeout8 https://hf-mirror.com 2>&1|head-1) && (curl -sI --connect-timeout8 https://storage.googleapis.com 2>&1|head-1) && (curl -sI --connect-timeout8 https://www.openslr.org 2>&1|head-1) && (curl -sI --connect-timeout8 https://s3.amazonaws.com 2>&1|head-1) && echo '===DISK===' && lsblk -d -o NAME,SIZE,TYPE,MOUNTPOINT,MODEL,ROTA && df -hT && echo '===IO===' && dd if=/dev/zero of=/tmp/io_test bs=64K count=16384 conv=fdatasync 2>&1 | tail-1 && dd if=/tmp/io_test of=/dev/null bs=64K 2>&1 | tail-1 && rm -f /tmp/io_test && echo '===DIR===' && du -sh /* 2>/dev/null | sort -rh | head-15 && du -sh DATA_ROOT/* 2>/dev/null | sort -rh | head-12 && echo '===TOOLS===' && which wget curl git python3 pip3 aria2c htop tmux 2>/dev/null && python3 --version 2>/dev/null && wget --version 2>/dev/null|head-1 && curl --version 2>/dev/null|head-1 && echo '===PORT===' && ss -tlnp 2>/dev/null | head-20"'''

# 尝试多个可能的ssh路径
ssh_paths = ['ssh', 'C:\\Windows\\System32\\OpenSSH\\ssh.exe', 
             r'C:\Program Files\OpenSSH-Win64\ssh.exe']

result = None
for spath in ssh_paths:
    try:
        result = subprocess.run(
            [spath, '-o', 'StrictHostKeyChecking=no', '-o', 'ConnectTimeout=20',
             'REDACTED_USER@REDACTED_GPU_HOST',
             '''hostname; uname -a; nproc; free -h | head -4; uptime;
               lsblk -d -o NAME,SIZE,TYPE,MOUNTPOINT,MODEL,ROTA;
               df -hT;
               ip -4 addr show | grep inet | grep -v 127;
               cat /etc/resolv.conf | grep nameserver;
               ping -c2 -W2 REDACTED_NAS_HOST | tail -1;
               curl -sI --connect-timeout8 https://github.com | head-1;
               curl -sI --connect-timeout8 https://hf-mirror.com | head-1;
               curl -sI --connect-timeout8 https://storage.googleapis.com | head-1;
               curl -sI --connect-timeout8 https://www.openslr.org | head-1;
               curl -sI --connect-timeout8 https://s3.amazonaws.com | head-1;
               which wget curl git python3 pip3 aria2c htop 2>/dev/null;
               python3 --version 2>/dev/null;
               wget --version 2>/dev/null | head-1;
               curl --version 2>/dev/null | head-1;
               ss -tlnp 2>/dev/null | head-20;
               du -sh /* 2>/dev/null | sort -rh | head-15;
               du -sh DATA_ROOT/* 2>/dev/null | sort -rh | head-12;
               dd if=/dev/zero of=/tmp/io_test bs=64K count=16384 conv=fdatasync 2>&1 | tail -1;
               dd if=/tmp/io_test of=/dev/null bs=64K 2>&1 | tail-1;
               rm -f /tmp/io_test'''],
            capture_output=True, text=True, timeout=120,
            stdin=subprocess.DEVNULL
        )
        if result.returncode == 0 or result.stdout.strip():
            print(f"\n✅ 通过 {spath} 连接成功!")
            break
    except FileNotFoundError:
        continue
    except Exception as e:
        print(f"   {spath}: {e}")
        continue

if result and result.returncode == 0:
    output = result.stdout.strip()
    print(f"\n{output[:5000]}")
    
    err = result.stderr.strip()
    if err:
        print(f"\n[stderr]: {err[:500]}")

elif result:
    print(f"\n❌ 返回码: {result.returncode}")
    print(f"stdout: {result.stdout[:500] if result.stdout else '(empty)'}")
    print(f"stderr: {result.stderr[:500] if result.stderr else '(empty)'}")

else:
    print("\n所有ssh路径都失败，请手动执行以下命令:")
    print()
    print("在您的SSH终端(已连接REDACTED_USER@REDACTED_GPU_HOST)中粘贴:")
    print("-" * 65)
    detect_cmd = """hostname && uname -a && nproc && free -h | head -4 && uptime && echo '---NET---' && ip -4 addr show | grep 'inet ' | grep -v 127 && ip route | grep default && cat /etc/resolv.conf | grep nameserver && echo '---CONN---' && (ping -c2 -W2 REDACTED_NAS_HOST | tail-1) && (curl -sI --connect-timeout8 https://github.com | head-1) && (curl -sI --connect-timeout8 https://hf-mirror.com | head-1) && (curl -sI --connect-timeout8 https://storage.googleapis.com | head-1) && (curl -sI --connect-timeout8 https://www.openslr.org | head-1) && (curl -sI --connect-timeout8 https://s3.amazonaws.com | head-1) && echo '---DISK---' && lsblk -d -o NAME,SIZE,TYPE,MOUNTPOINT,MODEL,ROTA && df -hT && echo '---IO---' && dd if=/dev/zero of=/tmp/io_test bs=64K count=16384 conv=fdatasync 2>&1 | tail-1 && dd if=/tmp/io_test of=/dev/null bs=64K 2>&1 | tail-1 && rm -f /tmp/io_test && echo '---DIR---' && du -sh /* 2>/dev/null | sort -rh | head-15 && du -sh DATA_ROOT/* 2>/dev/null | sort -rh | head-12 && echo '---TOOLS---' && which wget curl git python3 pip3 aria2c htop 2>/dev/null && python3 --version 2>/dev/null && wget --version 2>/dev/null|head-1 && curl --version 2>/dev/null|head-1 && echo '---PORT---' && ss -tlnp 2>/dev/null | head-20"""
    print(detect_cmd)
    print("-" * 65)
