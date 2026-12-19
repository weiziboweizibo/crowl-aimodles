import paramiko
import time

NAS_IP = "REDACTED_NAS_HOST"
NAS_USER = "REDACTED_USER"
NAS_PASS = "REDACTED_PASSWORD"

def ssh(cmd, t=30):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(NAS_IP, username=NAS_USER, password=NAS_PASS, timeout=t)
    i, o, e = c.exec_command(cmd, timeout=t)
    out = o.read().decode('utf-8', errors='replace')
    err = e.read().decode('utf-8', errors='replace')
    c.close()
    return out, err

print("=== 检查我们的aria2c状态 ===\n")

# 1. 检查PID是否存在
out, _ = ssh("cat /tmp/aria2_targz.pid 2>/dev/null; ps -p $(cat /tmp/aria2_targz.pid 2>/dev/null) -o pid,cmd 2>/dev/null", t=10)
print(f"PID文件内容 & 进程:\n{out}")

# 2. 查看标准输出日志(最重要!)
print("\n--- aria2_stdout.log (最后40行) ---")
out, _ = ssh("tail -50 /tmp/aria2_stdout.log 2>/dev/null", t=10)
print(out if out.strip() else "(空)")

# 3. 查看aria2c自身日志
print("\n--- aria2_targz.log (最后30行) ---")
out, _ = ssh("tail -30 /tmp/aria2_targz.log 2>/dev/null", t=10)
print(out if out.strip() else "(空)")

# 4. 检查输入文件是否正确生成
print("\n--- 输入文件前15行 ---")
out, _ = ssh("head -15 /tmp/aria2_targz.txt 2>/dev/null", t=10)
print(out if out.strip() else "(不存在)")

# 5. 检查是否有train.tar.gz开始出现
print("\n--- train.tar.gz 文件 ---")
out, _ = ssh("find NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleursDATA_ROOT/ -name 'train.tar.gz' -ls 2>/dev/null | head -10", t=10)
print(out if out.strip() else "(无)")

# 6. 尝试手动运行aria2c看看错误
print("\n--- 手动测试aria2c ---")
out, err = ssh("aria2c --version 2>&1; echo EXIT:$?", t=10)
print(out)
