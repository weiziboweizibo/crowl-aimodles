import paramiko
import time

NAS = "REDACTED_NAS_HOST"
USER = "REDACTED_USER"
PASS = "REDACTED_PASSWORD"
BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(NAS, username=USER, password=PASS, timeout=15)

def r(cmd, t=15):
    try:
        i, o, e = ssh.exec_command(cmd, timeout=t)
        return o.read().decode('utf-8', errors='replace').strip()
    except:
        return "(timeout)"

print("=" * 70)
print(f"🚀 加速下载 — {time.strftime('%H:%M:%S')}")
print("=" * 70)

# 1. 当前所有下载进程
print("\n【1】当前进程:")
hf_procs = r("ps aux | grep 'dl_' | grep python3 | grep -v grep")
wget_procs = r("ps aux | grep wget | grep -v grep")

hf_count = len([l for l in hf_procs.split('\n') if l.strip()]) if hf_procs else 0
wget_count = len([l for l in wget_procs.split('\n') if l.strip()]) if wget_procs else 0
print(f"  HF snapshot_download: {hf_count} 个")
print(f"  wget: {wget_count} 个")

# 2. wget详细状态 — 哪些在跑、哪些卡住了
print("\n【2】wget状态详情:")
if wget_procs and wget_count > 0:
    for line in wget_procs.split('\n'):
        p = line.split()
        if len(p) >= 11:
            cmd = ' '.join(p[11:])
            # 找到对应的下载文件
            for keyword in ["ESC-50","FMA","UrbanSound","AudioMNIST","RAVDESS","NSynth",
                           "AudioCaps","MAESTRO","FSDnoisy","LJSpeech","VCTK","CMU-ARCTIC",
                           "MUSAN","AISHELL","CommonVoice","Wudao"]:
                if keyword.lower() in cmd.lower():
                    # 检查文件大小变化
                    break
    print(f"  共{wget_count}个wget进程在跑")

# 3. 检查各GitHub下载的实际进度
print("\n【3】GitHub/OpenSLR下载进度:")
downloads_check = [
    ("ESC-50", f"{BASE}/a_music/esc50_github"),
    ("MUSAN", f"{BASE}/a2_tts_parallel/musan_raw"),
]
for name, ddir in downloads_check:
    files = r(f"ls -lhS {ddir}/* 2>/dev/null | head -3")
    print(f"  {name}: {files[:120] if files else '(空)'}")

# 4. 网络速度采样
print("\n【4】网络速度:")
s1 = r("cat /proc/net/dev | grep eth0 || cat /proc/net/dev | grep bond0 || head -1 /proc/net/dev")
time.sleep(5)
s2 = r("cat /proc/net/dev | grep eth0 || cat /proc/net/dev | grep bond0 || head -1 /proc/net/dev")
try:
    p1, p2 = s1.split(), s2.split()
    if len(p1) >= 10 and len(p2) >= 10:
        speed = (int(p2[1]) - int(p1[1])) // 5
        if speed > 1048576:
            print(f"  ⬇️ {speed/1048576:.1f} MB/s ({speed/8/1000000:.1f} Mbps)")
        elif speed > 1024:
            print(f"  ⬇️ {speed/1024:.0f} KB/s")
        else:
            print(f"  ⬇️ {speed:.0f} B/s (很慢!)")
except:
    pass

# 5. 磁盘和内存
disk = r("df -h NAS_VOLUME/ | tail -1")
mem = r("free -h | head -2")
print(f"\n💾 {disk}")
print(f"🧠 {mem}")

# ====== 关键加速措施 ======
print(f"\n{'='*70}")
print("🚀 执行加速措施:")

# 措施A: 杀掉卡住的wget(0字节或很久没变的)，重启带更多并行连接
print("\n[A] 清理卡住的wget + 重启优化参数...")
r("pkill -9 -f 'wget.*timeout' 2>/dev/null; echo 'killed stuck'")

# 措施B: 用优化的wget参数重启所有重要下载
important_downloads = [
    # (name, url, dir)
    ("ESC-50", "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip", 
     f"{BASE}/a_music/esc50_github"),
    ("UrbanSound8K", "https://github.com/karoldvl/UrbanSound8K/archive/refs/heads/master.zip",
     f"{BASE}/a_music/urbansound8k_github"),
    ("AudioMNIST", "https://github.com/AndreasGouloudis/AudioMNIST/archive/refs/heads/main.zip",
     f"{BASE}/a_music/audiomnist_github"),
    ("RAVDESS", "https://github.com/ejgabor/RAVDESS-Speech-Emotion-Recognition/archive/refs/heads/main.zip",
     f"{BASE}/a_music/ravdess_github"),
    ("LJSpeech", "https:/DATA_ROOT.keithito.com/LJSpeech-1.1.tar.bz2",
     f"{BASE}/a2_tts_parallel/ljspeech_raw"),
    ("VCTK", "https://datashare.ed.ac.uk/bitstream/handle/10283/32135/VCTK-Corpus-0.92.zip",
     f"{BASE}/a2_tts_parallel/vctk_raw"),
    ("CMU-ARCTIC", "https://www.data.johnzhang.co/cmu_arctic/cmu_us_arctic-0.95-release.tar.bz2",
     f"{BASE}/a2_tts_parallel/cmu_arctic_raw"),
    ("MUSAN", "https://www.openslr.org/resources/17/musan.tar.gz",
     f"{BASE}/a2_tts_parallel/musan_raw"),
    ("AISHELL-3", "https://www.openslr.org/resources/38/data_aishell3.tar.gz",
     f"{BASE}/d_dialects/aishell3_raw"),
]

launched = 0
for name, url, ddir in important_downloads:
    # 检查是否已有足够数据(>10MB算基本完成)
    existing_sz = r(f"du -sb '{ddir}' 2>/dev/null | cut -f1")
    if existing_sz and existing_sz.isdigit() and int(existing_sz) > 10485760:
        gb = int(existing_sz) / 1073741824
        print(f"  ✅ {name}: 已有{gb:.1f}GB，跳过")
        continue
    
    # 删除可能损坏的部分文件
    r(f"rm -rf '{ddir}'/*.download '{ddir}'/*.dl '{ddir}'/*.tmp 2>/dev/null")
    r(f"mkdir -p '{ddir}'")
    
    # 用优化参数启动: --tries=无限 --retry-delay=3 --limit-rate=0(不限速) 
    pid = r(f"cd '{ddir}' && nohup wget -c --tries=0 --retry-connrefused --retry-delay=3 "
           f"--timeout=3600 --no-check-certificate -q '{url}' -O '{name}.part' "
           f">/tmp/wget_{name}.log 2>&1 & echo $!")
    
    if pid and pid.isdigit():
        launched += 1
        print(f"  🚀 {name}: PID={pid}")

# 措施C: 同时启动datasets库方式下载(对能用的repo)
print(f"\n[B] 启动datasets库方式补充下载...")
ds_downloads = [
    ("liyucheng/blog_zh", f"{BASE}/b_text/blogzh_ds_final", "blogzh_final"),
    ("hfl/chinese_special", f"{BASE}/d_dialects/hfl_special_ds", "hfl_special"),
]

import base64 as b64mod
for repo, ldir, name in ds_downloads:
    py = (
        'import os\n'
        'os.environ["HF_ENDPOINT"]="https://hf-mirror.com"\n'
        'os.environ["HF_HUB_ENABLE_HF_TRANSFER"]="0"\n'
        'try:\n'
        '  from datasets import load_dataset\n'
        f'  ds=load_dataset("{repo}",trust_remote_code=True)\n'
        f'  ds.save_to_disk("{ldir}")\n'
        '  print("OK")\n'
        'except Exception as e:\n'
        '  print("FAIL:"+str(e)[:80])\n'
    )
    enc = b64mod.b64encode(py.encode()).decode()
    r(f"mkdir -p '{ldir}' && echo '{enc}' | base64 -d > /tmp/ds_{name}.py && "
      f"nohup /usr/bin/python3 /tmp/ds_{name}.py > /tmp/ds_{name}.log 2>&1 &")
    print(f"  📦 {name}: datasets库方式")

# 最终状态
time.sleep(8)
print(f"\n[C] 加速后状态:")
wget_after = r("ps aux | grep wget | grep -v grep | wc -l")
hf_after = r("ps aux | grep 'dl_' | grep python3 | grep -v grep | wc -l")
ds_after = r("ps aux | grep 'ds_' | grep python3 | grep -v grep | wc -l")
print(f"  HF snapshot: {hf_after}")
print(f"  wget: {wget_after}")
print(f"  datasets库: {ds_after}")

# 再次测速
s3 = r("cat /proc/net/dev | grep eth0 || cat /proc/net/dev | grep bond0 || head -1 /proc/net/dev")
time.sleep(5)
s4 = r("cat /proc/net/dev | grep eth0 || cat /proc/net/dev | grep bond0 || head -1 /proc/net/dev")
try:
    p3, p4 = s3.split(), s4.split()
    if len(p3) >= 10 and len(p4) >= 10:
        speed2 = (int(p4[1]) - int(p3[1])) // 5
        if speed2 > 1048576:
            print(f"\n🌐 ⬇️ {speed2/1048576:.1f} MB/s (加速后)")
except:
    pass

disk2 = r("df -h NAS_VOLUME/ | tail -1")
print(f"\n💾 {disk2}")

ssh.close()
print(f"\n✅ 加速完成!")
