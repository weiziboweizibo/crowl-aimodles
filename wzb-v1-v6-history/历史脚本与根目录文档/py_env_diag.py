import paramiko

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

print("=== Python环境诊断 ===\n")

# 1. 所有python版本
cmds = [
    ("/usr/bin/python3 --version", "系统python3"),
    ("python3 --version", "默认python3"),
    ("which -a python3", "所有python3位置"),
    ("ls -la /usr/bin/python3*", "系统python二进制"),
]
for cmd, desc in cmds:
    out, _ = ssh(cmd)
    print(f"[{desc}] {cmd}")
    print(f"  -> {out.strip()}")

# 2. huggingface_hub实际安装位置
print("\n--- huggingface_hub 安装位置 ---")
out, _ = ssh("find /REDACTED_HOME/.local -name 'huggingface*' -type d 2>/dev/null; find /usr/lib -name 'huggingface*' -type d 2>/dev/null; find /usr/local -name 'huggingface*' -type d 2>/dev/null")
print(out)

# 3. 各python的import测试
print("\n--- import测试 ---")
tests = [
    "/usr/bin/python3 -c 'import sys; print(sys.path)'",
    "/usr/bin/python3 -c 'import huggingface_hub; print(huggingface_hub.__file__)' 2>&1",
    "python3 -c 'import sys; print(sys.path)' 2>&1",
    "python3 -c 'import huggingface_hub; print(huggingface_hub.__file__)' 2>&1",
]
for cmd in tests:
    out, _ = ssh(cmd)
    print(f"  {cmd[:70]}")
    for line in out.strip().split('\n')[:3]:
        print(f"    {line}")

# 4. 检查v5生成的.py文件
print("\n--- v5生成的下载脚本 ---")
out, _ = ssh("ls -la NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/dl_*.py 2>/dev/null | head -5; echo '---'; head -10 NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/dl_hplt30.py 2>/dev/null || echo '(不存在)'")
print(out)
