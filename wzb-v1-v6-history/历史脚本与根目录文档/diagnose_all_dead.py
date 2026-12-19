import paramiko
import time

NAS = "REDACTED_NAS_HOST"
USER = "REDACTED_USER"
PASS = "REDACTED_PASSWORD"
BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(NAS, username=USER, password=PASS, timeout=15)

def r(cmd, t=12):
    try:
        i, o, e = ssh.exec_command(cmd, timeout=t)
        return o.read().decode('utf-8', errors='replace').strip()
    except:
        return "(timeout)"

print("=" * 70)
print(f"🔍 深度诊断 — {time.strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 70)

# 1. 所有python3和wget进程
print("\n【1】所有活跃进程:")
all_py = r("ps aux | grep python3 | grep -v grep")
all_wget = r("ps aux | grep wget | grep -v grep")
print(f"  Python3: {len([l for l in all_py.split(chr(10)) if l.strip()]) if all_py else 0} 个")
if all_py:
    for line in all_py.split('\n')[:10]:
        p = line.split()
        if len(p) >= 11:
            print(f"    PID={p[1]} CPU={p[2]}% MEM={p[3]}% → {p[11].split('/')[-1]}")
print(f"  Wget: {len([l for l in all_wget.split(chr(10)) if l.strip()]) if all_wget else 0} 个")

# 2. b_text为什么突然到3.8T？检查大目录
print("\n【2】b_text 大目录 TOP10:")
btop = r("du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/*/ 2>/dev/null | sort -rh | head -10")
if btop:
    for line in btop.split('\n'):
        print(f"  {line}")

# 3. HF原始任务日志 — 为什么全停了？
print("\n【3】HF原始任务日志最后状态:")
for name in ["fineweb", "fineweb_edu", "c4_clean", "pile_dedup", "pile_uncopyrighted", "fleurs_v2"]:
    logpath = f"NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/hf_{name}.log"
    last = r(f"tail -2 {logpath} 2>/dev/null")
    sz = r(f"wc -c < {logpath} 2>/dev/null")
    icon = "✅" if "[DONE]" in (last or "") else "❌" if "[ERROR]" in (last or "") else "⏳"
    print(f"  {icon} {name:20s} ({sz}B): {(last or '')[-80:]}")

# 4. wget日志 — 为什么也停了？
print("\n【4】wget下载日志:")
for name in ["ESC-50","MUSAN","LJSpeech","VCTK","AISHELL-3","UrbanSound8K","AudioMNIST","RAVDESS"]:
    logpath = f"/tmp/wget_{name}.log"
    last = r(f"tail -2 {logpath} 2>/dev/null")
    sz = r(f"ls -lh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/a_music/esc50_github/ESC-50* "
              f"NAS_VOLUME/科研素材/v42_infinite_dataset/raw/a2_tts_parallel/musan_raw/MUSAN* "
              f"NAS_VOLUME/科研素材/v42_infinite_dataset/raw/a2_tts_parallel/ljspeech_raw/LJSpeech* "
              f"2>/dev/null | head -1 | awk '{{print $5}}' 2>/dev/null")
    print(f"  {name:20s}: 文件={sz or '?'} 日志={(last or '')[-60:]}")

# 5. 磁盘
disk = r("df -h NAS_VOLUME/ | tail -1")
print(f"\n💾 {disk}")

# 网络速度
s1 = r("cat /proc/net/dev | grep eth0 || cat /proc/net/dev | grep bond0 || head -1 /proc/net/dev")
time.sleep(3)
s2 = r("cat /proc/net/dev | grep eth0 || cat /proc/net/dev | grep bond0 || head -1 /proc/net/dev")
try:
    p1, p2 = s1.split(), s2.split()
    if len(p1) >= 10 and len(p2) >= 10:
        sp = (int(p2[1]) - int(p1[1])) // 3
        if sp > 1048576:
            print(f"\n🌐 ⬇️ {sp/1048576:.1f} MB/s")
except:
    pass

ssh.close()

print("\n" + "=" * 70)
