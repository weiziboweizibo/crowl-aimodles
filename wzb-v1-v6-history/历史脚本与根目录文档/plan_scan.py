import paramiko

NAS_IP = "REDACTED_NAS_HOST"
NAS_USER = "REDACTED_USER"
NAS_PASS = "REDACTED_PASSWORD"

def ssh(cmd, t=60):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(NAS_IP, username=NAS_USER, password=NAS_PASS, timeout=t)
    i, o, e = c.exec_command(cmd, timeout=t)
    out = o.read().decode('utf-8', errors='replace')
    err = e.read().decode('utf-8', errors='replace')
    c.close()
    return out, err

print("=" * 70)
print("  📋 读取完整下载计划 + 统计缺口")
print("=" * 70)

# 1. 完整下载脚本
out, _ = ssh("cat NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/download_v15_allfix.sh 2>/dev/null", t=15)
lines = out.strip().split('\n')
print(f"\n[1] 脚本总行数: {len(lines)}")
print("--- 脚本完整内容 ---")
print(out[:8000])
if len(out) > 8000:
    print(f"\n... 还有 {len(out)-8000} 字符")

# 2. 汇总所有空目录(需要下载的)
print("\n\n[2] 所有空目录(<100K)汇总:")
cmd = r"""
BASE="NAS_VOLUME/科研素材/v42_infinite_dataset/raw"
echo "=== 空目录列表 (<100K) ==="
find "$BASE" -maxdepth 2 -type d | while read d; do
    sz=$(du -sb "$d" 2>/dev/null | cut -f1)
    if [ "$sz" -lt 102400 ] && [ "$sz" -gt 0 ]; then
        echo "${sz}B $d"
    fi
done | sort -n
"""
out, _ = ssh(cmd, t=30)
print(out)

# 3. 绿联aria2c可用性确认
print("\n[3] 绿联aria2c信息:")
out, _ = ssh("ls -la NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c; NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c --version 2>&1 | head -1", t=10)
print(out)

# 4. curl并发能力测试
print("\n[4] curl并行下载测试:")
out, _ = ssh("curl --version | grep 'features' | head -1; echo '---'; curl --help | grep -c parallel", t=5)
print(out)

print("\n" + "=" * 70)
