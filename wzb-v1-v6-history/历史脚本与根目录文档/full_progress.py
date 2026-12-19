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
print(f"📊 下载进度 — {time.strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 70)

# 1. 磁盘
disk = r("df -h NAS_VOLUME/ | tail -1")
print(f"\n💾 {disk}")

# 2. 原始HF下载进程(6个大任务)
print("\n【A】原始HF大任务:")
hf_procs = r("ps aux | grep 'dl_' | grep python3 | grep -v grep")
if hf_procs:
    for line in hf_procs.split('\n'):
        p = line.split()
        if len(p) >= 11:
            name = p[11].split('/')[-1].replace('dl_','').replace('.py','')
            print(f"  🔄 PID={p[1]} CPU={p[2]}% → {name}")

# 3. wget进程(GitHub/OpenSLR等)
print(f"\n【B】wget下载进程:")
wget_procs = r("ps aux | grep wget | grep -v grep | wc -l")
print(f"  总数: {wget_procs}")

# wget详细状态
wget_detail = r("ps aux | grep wget | grep -v grep")
if wget_detail:
    for line in wget_detail.split('\n'):
        parts = line.split()
        if len(parts) >= 11:
            cmd_part = ' '.join(parts[11:])
            short = cmd_part[-60:]
            print(f"  📥 PID={parts[1]} CPU={parts[2]}% → {short}")

# 4. datasets库进程
ds_procs = r("ps aux | grep 'ds_' | grep python3 | grep -v grep")
if ds_procs:
    print(f"\n【C】datasets库进程:")
    for line in ds_procs.split('\n'):
        p = line.split()
        if len(p) >= 11:
            print(f"  📦 PID={p[1]} → {p[11]}")

# 5. 各GitHub下载文件大小(快速检查)
print(f"\n【D】GitHub/原始源下载进度:")
downloads_check = [
    ("ESC-50", f"{BASE}/a_music/esc50_github"),
    ("FMA/GTZAN", f"{BASE}/a_music/fma_github"),
    ("UrbanSound8K", f"{BASE}/a_music/urbansound8k_github"),
    ("AudioMNIST", f"{BASE}/a_music/audiomnist_github"),
    ("RAVDESS", f"{BASE}/a_music/ravdess_github"),
    ("NSynth", f"{BASE}/a_music/nsynth_github"),
    ("AudioCaps", f"{BASE}/a_music/audiocaps_github"),
    ("MAESTRO", f"{BASE}/a_music/maestro_github"),
    ("FSDnoisy18k", f"{BASE}/a_music/fsdnoisy18k_github"),
    ("LJSpeech", f"{BASE}/a2_tts_parallel/ljspeech_raw"),
    ("VCTK", f"{BASE}/a2_tts_parallel/vctk_raw"),
    ("CMU-ARCTIC", f"{BASE}/a2_tts_parallel/cmu_arctic_raw"),
    ("MUSAN", f"{BASE}/a2_tts_parallel/musan_raw"),
    ("AISHELL-3", f"{BASE}/d_dialects/aishell3_raw"),
    ("CV13", f"{BASE}/d_dialects/cv13_raw"),
]

for name, ddir in downloads_check:
    # 查找目录中的任何下载文件
    file_info = r(f"ls -lhS {ddir}/*.dl {ddir}/*.download {ddir}/*.zip {ddir}/*.tar.gz {ddir}/*.tar.bz2 2>/dev/null | head -1 | awk '{{print $5,$9}}'")
    if not file_info or "No such" in file_info:
        # 可能已解压完成，查子目录
        subdirs = r(f"ls -d {ddir}/*/ 2>/dev/null | wc -l")
        total_sz = r(f"du -sh {ddir} 2>/dev/null | cut -f1")
        if subdirs and int(subdirs) > 0:
            print(f"  ✅ {name:20s}: {total_sz} ({subdirs}个子目录)")
        else:
            print(f"  ⏳ {name:20s}: (等待开始...)")
    else:
        sz = file_info.split()[0] if file_info else "?"
        print(f"  📥 {name:20s}: {sz}")

# 6. b_text/c_code/d_dialects 大小变化
print(f"\n【E】Phase总大小:")
for phase, path in [("b_text","b_text"),("c_code","c_code"),("d_dialects","d_dialects"),("a_music","a_music")]:
    sz = r(f"du -sh {BASE}/{path} 2>/dev/null | cut -f1")
    print(f"  {phase:12s}: {sz}")

# 网络速度
s1 = r("cat /proc/net/dev | grep eth0 || cat /proc/net/dev | grep bond0 || head -1 /proc/net/dev")
time.sleep(3)
s2 = r("cat /proc/net/dev | grep eth0 || cat /proc/net/dev | grep bond0 || head -1 /proc/net/dev")
try:
    p1, p2 = s1.split(), s2.split()
    if len(p1) >= 10 and len(p2) >= 10:
        speed = (int(p2[1]) - int(p1[1])) // 3
        if speed > 1048576:
            print(f"\n🌐 ⬇️ {speed/1048576:.1f} MB/s")
        elif speed > 1024:
            print(f"\n🌐 ⬇️ {speed/1024:.0f} KB/s")
except:
    pass

ssh.close()
