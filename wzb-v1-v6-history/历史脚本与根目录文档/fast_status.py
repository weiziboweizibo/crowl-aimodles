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

def r(cmd, t=20):
    i, o, e = ssh.exec_command(cmd, timeout=t)
    return o.read().decode('utf-8', errors='replace').strip()

print("=" * 70)
print(f"📊 下载进度报告 — {time.strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 70)

# 活跃进程
print("\n🔄 活跃进程:")
procs = r("ps aux | grep 'dl_' | grep python3 | grep -v grep")
if procs:
    for line in procs.split('\n'):
        parts = line.split()
        if len(parts) >= 11:
            print(f"  PID={parts[1]} CPU={parts[2]}% MEM={parts[3]}% → {parts[11].split('/')[-1]}")
else:
    print("  (无)")

# 进程数
pcnt = r("ps aux | grep 'dl_' | grep python3 | grep -v grep | wc -l")
print(f"\n  总活跃: {pcnt}")

# b_text TOP子目录 (快速)
print("\n📖 b_text TOP10:")
btop = r("du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/*/ 2>/dev/null | sort -rh | head -10")
if btop:
    for line in btop.split('\n'):
        print(f"  {line}")

# d_dialects TOP5  
print("\n🗣️ d_dialects TOP5:")
dtop = r("du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/*/ 2>/dev/null | sort -rh | head -5")
if dtop:
    for line in dtop.split('\n'):
        print(f"  {line}")

# a_music 全部
print("\n🎵 a_music:")
am = r("du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/a_music/*/ 2>/dev/null | sort -rh")
if am:
    for line in am.split('\n'):
        print(f"  {line}")

# c_code TOP5
print("\n💻 c_code TOP5:")
ctop = r("du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/*/ 2>/dev/null | sort -rh | head -5")
if ctop:
    for line in ctop.split('\n'):
        print(f"  {line}")

# 磁盘
disk = r("df -h NAS_VOLUME/ | tail -1")
print(f"\n💾 {disk}")

# raw总大小(快速方式)
raw_bytes = r("du -sb NAS_VOLUME/科研素材/v42_infinite_dataset/raw 2>/dev/null | cut -f1")
if raw_bytes:
    gb = int(raw_bytes) / 1073741824
    tb = gb / 1024
    if tb >= 1:
        print(f"   raw/: {tb:.2f} TB ({gb:.0f} GB)")
    else:
        print(f"   raw/: {gb:.1f} GB")

# 网络
s1 = r("cat /proc/net/dev | grep eth0 || cat /proc/net/dev | grep bond0 || cat /proc/net/dev | grep enp | head -1")
time.sleep(3)
s2 = r("cat /proc/net/dev | grep eth0 || cat /proc/net/dev | grep bond0 || cat /proc/net/dev | grep enp | head -1")
try:
    p1, p2 = s1.split(), s2.split()
    if len(p1) >= 10 and len(p2) >= 10:
        speed = (int(p2[1]) - int(p1[1])) // 3
        if speed > 1048576:
            print(f"\n🌐 ⬇️ {speed/1048576:.1f} MB/s ({speed/8/1000000:.1f} Mbps)")
        elif speed > 1024:
            print(f"\n🌐 ⬇️ {speed/1024:.0f} KB/s")
except:
    pass

# 最近完成的(快速)
print("\n✅ 最近完成:")
recent_done = r("find " + LOGDIR + " -name 'hf_*.log' -mmin -120 -exec grep -l '\\[DONE\\]' {} \\; 2>/dev/null | xargs -I{} basename {} .log | sed 's/hf_//' | tail -12")
if recent_done:
    for name in recent_done.split('\n'):
        print(f"  ✅ {name}")

ssh.close()
