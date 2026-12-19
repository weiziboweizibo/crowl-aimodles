import paramiko

NAS_IP = "REDACTED_NAS_HOST"
NAS_USER = "REDACTED_USER"
NAS_PASS = "REDACTED_PASSWORD"
BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset"

def ssh(cmd, t=120):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(NAS_IP, username=NAS_USER, password=NAS_PASS, timeout=t)
    i, o, e = c.exec_command(cmd, timeout=t)
    out = o.read().decode('utf-8', errors='replace')
    err = e.read().decode('utf-8', errors='replace')
    c.close()
    return out, err

print("=" * 70)
print("  📦 v42_infinite_dataset 完整扫描 (目标: 找出缺失的0.4TB)")
print("=" * 70)

# 1. 顶层目录结构
print("\n[1] 顶层目录结构及大小:")
out, _ = ssh(f"du -sh {BASE}/*/ 2>/dev/null | sort -rh", t=60)
print(out)

# 2. raw/ 下的子目录
print("\n[2] raw/ 子目录详情:")
out, _ = ssh(f"du -sh {BASE}/raw/*/ 2>/dev/null | sort -rh", t=60)
print(out)

# 3. raw/d_dialects/ 下的数据集
print("\n[3] raw/d_dialects/ 数据集:")
out, _ = ssh(f"ls -la {BASE}/raw/d_dialects/ 2>/dev/null", t=15)
print(out)
out, _ = ssh(f"du -sh {BASE}/raw/d_dialects/*/ 2>/dev/null | sort -rh", t=60)
print(out)

# 4. 检查是否有 .incomplete 文件(所有位置)
print("\n[4] 全局 .incomplete 文件扫描:")
out, _ = ssh(f"find {BASE} -name '*.incomplete' -ls 2>/dev/null | head -30")
if out.strip():
    print(out)
else:
    print("  (无)")

# 5. 检查 download_v15 脚本(了解原始下载计划)
print("\n[5] 下载脚本内容 (了解完整下载计划):")
out, _ = ssh(f"cat {BASE}/nas_download_scripts/download_v15_allfix.sh 2>/dev/null | head -80", t=10)
if out.strip():
    print(out)
else:
    # 尝试其他位置
    out, _ = ssh("find " + BASE + " -name '*.sh' -exec echo '=== {} ===' \\; -exec head -30 {} \\; 2>/dev/null | head -100", t=20)
    if out.strip():
        print(out[:2000])
    else:
        # 搜索home目录
        out, _ = ssh("find /REDACTED_HOME -name 'download*.sh' -maxdepth 2 2>/dev/null", t=10)
        print(f"  脚本位置: {out.strip() or '(未找到)'}")

# 6. 检查是否有其他大目录在 raw/ 外面
print("\n[6] BASE 下非raw目录:")
out, _ = ssh(f"for d in {BASE}/*/; do [ -d '$d' ] && [ '$d' != '{BASE}/raw/' ] && du -sh '$d'; done 2>/dev/null | sort -rh")
print(out if out.strip() else "(无)")

# 7. 总大小确认
print("\n[7] 各层级总大小:")
for path in [BASE, f"{BASE}/raw", f"{BASE}/raw/d_dialects"]:
    out, _ = ssh(f"du -sh {path} 2>/dev/null")
    print(f"  {out.strip()}")

# 8. 磁盘空间
print("\n[8] 磁盘:")
out, _ = ssh("df -h NAS_VOLUME/ | tail -1")
print(f"  {out.strip()}")

# 9. 最近修改的文件(看最后活跃时间)
print("\n[9] 最后活跃时间 (最近修改的大文件):")
out, _ = ssh("find " + BASE + " -type f -size +100M -printf '%T+ %s %p\\n' 2>/dev/null | sort -r | head -15")
if out.strip():
    for line in out.strip().split('\n')[:15]:
        print(f"  {line}")
else:
    print("(无)")

print("\n" + "=" * 70)
