import paramiko
import time

NAS = "REDACTED_NAS_HOST"
USER = "REDACTED_USER"
PASS = "REDACTED_PASSWORD"
BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(NAS, username=USER, password=PASS, timeout=15)

def r(cmd, t=20):
    i, o, e = ssh.exec_command(cmd, timeout=t)
    return o.read().decode('utf-8', errors='replace').strip()

print("=" * 70)
print(f"📊 下载进度 — {time.strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 70)

# 1. 活跃进程
print("\n🔄 活跃进程:")
procs = r("ps aux | grep 'dl_' | grep python3 | grep -v grep")
if procs:
    for line in procs.split('\n'):
        parts = line.split()
        if len(parts) >= 11:
            print(f"  PID={parts[1]} CPU={parts[2]}% MEM={parts[3]}% → {parts[11].split('/')[-1]}")

# 2. 磁盘
disk = r("df -h NAS_VOLUME/ | tail -1")
print(f"\n💾 {disk}")

# 3. raw总大小(用du -sb快)
raw_b = r(f"du -sb {BASE} 2>/dev/null | cut -f1")
if raw_b:
    tb = int(raw_b) / 1099511627776
    print(f"   raw/: {tb:.2f} TB ({int(raw_b)//1073741824} GB)")

# 4. 只查小目录的size (a_music, c_code, d_dialects子目录不多不会超时)
for label, path in [("a_music", f"{BASE}/a_music"), ("c_code", f"{BASE}/c_code"), ("d_dialects", f"{BASE}/d_dialects"), ("a2_tts", f"{BASE}/a2_tts_parallel")]:
    sz = r(f"du -sh {path} 2>/dev/null | cut -f1")
    print(f"\n   {label}: {sz}")

# 5. b_text 用 ls 看大子目录名 + 单个du快速检查几个关键目录
print("\n📖 b_text 关键数据集:")
for name in ["fineweb", "fineweb_edu", "c4_clean", "pile_dedup", "pile_uncopyrighted", "wikipedia_hf", "cosmopedia", "openwebtext", "redpajama_sample"]:
    sz = r(f"du -sh {BASE}/b_text/{name} 2>/dev/null | cut -f1")
    if sz and sz != "0":
        print(f"   {name:25s}: {sz}")

# 6. 网络
s1 = r("cat /proc/net/dev | grep eth0 || cat /proc/net/dev | grep bond0 || head -1 /proc/net/dev")
time.sleep(3)
s2 = r("cat /proc/net/dev | grep eth0 || cat /proc/net/dev | grep bond0 || head -1 /proc/net/dev")
try:
    p1, p2 = s1.split(), s2.split()
    if len(p1) >= 10 and len(p2) >= 10:
        speed = (int(p2[1]) - int(p1[1])) // 3
        if speed > 1048576:
            print(f"\n🌐 ⬇️ {speed/1048576:.1f} MB/s ({speed/8/1000000:.1f} Mbps)")
        elif speed > 1024:
            print(f"\n🌐 ⬇️ {speed/1024:.0f} KB/s")
        else:
            print(f"\n🌐 ⬇️ {speed:.0f} B/s")
except Exception:
    pass

ssh.close()
