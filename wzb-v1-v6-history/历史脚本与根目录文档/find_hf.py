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

print("=== 寻找 hf CLI 和正确的Python ===\n")

# 1. 找所有python和hf
print("[1] 查找hf命令位置:")
out, _ = ssh("which hf 2>/dev/null; which hf-cli 2>/dev/null; find /usr /home /opt -name 'hf' -type f 2>/dev/null | head -10; pip show huggingface-hub 2>/dev/null | head -5")
print(out if out.strip() else "(未找到)")

# 2. 所有python
print("\n[2] 所有Python:")
out, _ = ssh("which -a python3 python 2>/dev/null; ls /usr/bin/python* /REDACTED_HOME/.local/bin/python* 2>/dev/null; find /home -name 'python*' -type f 2>/dev/null | head -10")
print(out)

# 3. pip list看哪些python有huggingface
print("\n[3] 检查各Python的包:")
cmds = [
    "/usr/bin/python3 -c 'import huggingface_hub; print(huggingface_hub.__version__)' 2>&1",
    "python3 -c 'import huggingface_hub; print(huggingface_hub.__version__)' 2>&1",
    "pip3 list 2>/dev/null | grep -i hugging",
    "pip list 2>/dev/null | grep -i hugging",
]
for cmd in cmds:
    out, _ = ssh(cmd, t=15)
    print(f"  {cmd[:60]} -> {out.strip() or '(无)'}")

# 4. 检查之前成功的下载用的什么
print("\n[4] 之前成功下载的进程信息:")
out, _ = ssh("cat /proc/*/cmdline 2>/dev/null | tr '\\0' ' ' | grep -i 'hf\\|huggingface\\|python' | head -10")
if out.strip():
    for line in out.strip().split('\n')[:5]:
        print(f"  {line}")
else:
    print("  (无)")

# 5. 尝试安装
print("\n[5] 尝试安装huggingface_hub:")
out, _ = ssh("/usr/bin/pip3 install huggingface_hub[cli] 2>&1 | tail -5", t=120)
print(out)
