import paramiko
import time

NAS = "REDACTED_NAS_HOST"
USER = "REDACTED_USER"
PASS = "REDACTED_PASSWORD"
BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw"
LOGDIR = f"{BASE}/../nas_download_scripts/logs"

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(NAS, username=USER, password=PASS, timeout=15)

def r(cmd, t=60):
    i, o, e = ssh.exec_command(cmd, timeout=t)
    return o.read().decode('utf-8', errors='replace').strip()

print("=" * 70)
print("🔍 深度诊断 — 下载进程实际状态")
print("=" * 70)

# 1. 所有python3进程详情
print("\n--- 所有python3进程 ---")
procs = r("ps aux | grep python3 | grep -v grep")
if procs:
    for line in procs.split('\n'):
        print(f"  {line}")
else:
    print("  (无python3进程!)")

# 2. 检查哪些日志有实际内容 (非0KB)
print("\n--- 有实际内容的日志 (>1KB) ---")
logs_cmd = "find " + LOGDIR + " -name 'hf_*.log' -size +1k -exec ls -lS {} \\; | head -30"
big_logs = r(logs_cmd)
if big_logs:
    for line in big_logs.split('\n'):
        print(f"  {line}")
else:
    print("  (无)")

# 3. 检查最近修改的日志(说明有活动)
print("\n--- 最近10分钟内修改的日志 ---")
recent_cmd = "find " + LOGDIR + " -name 'hf_*.log' -mmin -10 -exec ls -lt {} \\; | head -20"
recent = r(recent_cmd)
if recent:
    for line in recent.split('\n'):
        print(f"  {line}")
else:
    print("  (无近期活动)")

# 4. 检查各Phase目录中最大的子目录 (实际下载数据)
print("\n--- 各Phase最大子目录TOP5 (真实数据量) ---")

for phase, path in [
    ("a_music", f"{BASE}/a_music"),
    ("b_text", f"{BASE}/b_text"),
    ("c_code", f"{BASE}/c_code"),
    ("d_dialects", f"{BASE}/d_dialects"),
]:
    top5 = r(f"du -sh {path}/*/ 2>/dev/null | sort -rh | head -5")
    print(f"\n  [{phase}]")
    if top5:
        for line in top5.split('\n'):
            print(f"    {line}")
    else:
        print(f"    (空)")

# 5. b_text 详细 — 哪些真正有大文件
print("\n--- b_text 中 >100MB 的子目录 ---")
big_b = r(f"for d in {BASE}/b_text/*/; do sz=$(du -sb '$d' 2>/dev/null | cut -f1); if [ $sz -gt 104857600 ]; then echo \"$sz $(basename $d)\"; fi; done | sort -rn | head -20")
if big_b:
    for line in big_b.split('\n'):
        sz_bytes = int(line.split()[0])
        name = ' '.join(line.split()[1:])
        print(f"  {sz_bytes/1073741824:.1f} GB  {name}")
else:
    print("  (无 >100MB 的目录)")

# 6. c_code 详细
print("\n--- c_code 中 >100MB 的子目录 ---")
big_c = r(f"for d in {BASE}/c_code/*/; do sz=$(du -sb '$d' 2>/dev/null | cut -f1); if [ $sz -gt 104857600 ]; then echo \"$sz $(basename $d)\"; fi; done | sort -rn | head -20")
if big_c:
    for line in big_c.split('\n'):
        sz_bytes = int(line.split()[0])
        name = ' '.join(line.split()[1:])
        print(f"  {sz_bytes/1073741824:.1f} GB  {name}")
else:
    print("  (无 >100MB 的目录)")

# 7. a_music 详细
print("\n--- a_music 全部子目录大小 ---")
all_music = r(f"du -sh {BASE}/a_music/*/ 2>/dev/null | sort -rh")
if all_music:
    for line in all_music.split('\n'):
        print(f"  {line}")

# 8. 网络速度采样
print("\n🌐 网络速度:")
s1 = r("cat /proc/net/dev | grep eth0 || cat /proc/net/dev | grep bond0 || cat /proc/net/dev | grep enp | head -1")
time.sleep(3)
s2 = r("cat /proc/net/dev | grep eth0 || cat /proc/net/dev | grep bond0 || cat /proc/net/dev | grep enp | head -1")
try:
    p1, p2 = s1.split(), s2.split()
    if len(p1) >= 10 and len(p2) >= 10:
        speed = (int(p2[1]) - int(p1[1])) // 3
        if speed > 1048576:
            print(f"  ⬇️ {speed/1048576:.1f} MB/s ({speed/8/1000000:.1f} Mbps)")
        elif speed > 1024:
            print(f"  ⬇️ {speed/1024:.0f} KB/s")
        else:
            print(f"  ⬇️ {speed:.0f} B/s")
except Exception as ex:
    print(f"  测量失败: {ex}")

# 9. 磁盘
disk = r("df -h NAS_VOLUME/ | tail -1")
raw_total = r(f"du -sh {BASE}")
print(f"\n💾 磁盘: {disk}")
print(f"   raw/: {raw_total}")

ssh.close()
