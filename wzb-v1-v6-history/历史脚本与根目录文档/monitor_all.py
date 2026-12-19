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

def run(cmd, t=30):
    i, o, e = ssh.exec_command(cmd, timeout=t)
    return o.read().decode('utf-8', errors='replace').strip()

print("=" * 70)
print("📊 全量补齐下载 - 实时监控")
print("=" * 70)

# 1. 进程数
procs = run("ps aux | grep 'dl_' | grep python3 | grep -v grep | wc -l")
print(f"\n🔄 活跃下载数: {procs}")

# 2. 最近启动的进程
print("\n--- 最近20个下载进程 ---")
recent = run("ps aux | grep 'dl_' | grep python3 | grep -v grep | tail -20")
if recent:
    for line in recent.split('\n'):
        parts = line.split()
        if len(parts) >= 11:
            pid = parts[1]
            cpu = parts[2]
            mem = parts[3]
            name = parts[11].split('/')[-1] if len(parts) > 11 else '?'
            print(f"  PID={pid} CPU={cpu}% MEM={mem}% → {name}")

# 3. 日志统计
print("\n--- 各批次日志状态 (START/DONE/ERROR) ---")
for batch_name, pattern in [
    ("A3音乐", "fma_large\\|jamendo\\|musicnet\\|audioslm\\|audioset\\|freesound"),
    ("B1中文", "wikipedia_cn\\|belle_\\|opencluster\\|blog_zh\\|chinese_\\|clue_cail\\|medical"),
    ("B2英文", "openwebtext\\|cc_en\\|wikitext103\\|pile_\\|bookcorpus\\|realnews\\|fineweb\\|c4_clean\\|redpajama\\|arxiv_dataset\\|gutenberg\\|hh_rlhf\\|chatbot_arena"),
    ("C代码", "sc_\\|codeparrot\\|codealpaca\\|codexgrids\\|leetcode\\|codegeex\\|dracula\\|codeact\\|math_instruct"),
    ("D方言", "mms_\\|fleurs_v2\\|commonvoice17\\|polyai\\|expresso\\|espnet\\|wenetspeech\\|chinese_speech\\|chinese_special\\|ravdess\\|urban_sound"),
    ("TTS增强", "ljspeech_hf\\|musan_\\|commonvoice13\\|vctk_zero\\|jvs001\\|openmusic\\|midi_"),
]:
    started = run(f"grep -l '\\[START\\]' {LOGDIR}/hf_*.log 2>/dev/null | xargs grep -l '{pattern}' 2>/dev/null | wc -l")
    done = run(f"grep '\\[DONE\\]' {LOGDIR}/hf_*.log 2>/dev/null | grep '{pattern}' | wc -l")
    error = run(f"grep '\\[ERROR\\]' {LOGDIR}/hf_*.log 2>/dev/null | grep '{pattern}' | wc -l")
    print(f"  {batch_name}: 已启动={started} ✅完成={done} ❌错误={error}")

# 4. 磁盘空间
print("\n💾 磁盘:")
disk = run("df -h NAS_VOLUME/ | tail -1")
print(f"  {disk}")

# 5. 网络速度估算 (采样 /proc/net/dev)
print("\n🌐 网络 (采样中...)")

sample1 = run("cat /proc/net/dev | grep eth0 || cat /proc/net/dev | grep bond0 || cat /proc/net/dev | grep enp | head -1")
time.sleep(2)
sample2 = run("cat /proc/net/dev | grep eth0 || cat /proc/net/dev | grep bond0 || cat /proc/net/dev | grep enp | head -1")

if sample1 and sample2:
    try:
        p1 = sample1.split()
        p2 = sample2.split()
        if len(p1) >= 10 and len(p2) >= 10:
            rx1, tx1 = int(p1[1]), int(p1[9])
            rx2, tx2 = int(p2[1]), int(p2[9])
            dl_speed = (rx2 - rx1) / 2  # bytes/sec
            ul_speed = (tx2 - tx1) / 2
            if dl_speed > 1048576:
                print(f"  ⬇️ 下载: {dl_speed/1048576:.2f} MB/s ({dl_speed/8/1000000:.1f} Mbps)")
            elif dl_speed > 1024:
                print(f"  ⬇️ 下载: {dl_speed/1024:.1f} KB/s")
            else:
                print(f"  ⬇️ 下载: {dl_speed:.0f} B/s")
    except:
        pass

# 6. 目录大小变化
print("\n📁 各Phase目录大小:")
for d in ["a_music", "b_text", "c_code", "d_dialects", "a2_tts_parallel"]:
    sz = run(f"du -sh {BASE}/{d} 2>/dev/null | cut -f1")
    print(f"  {d}/: {sz}")

total = run(f"du -sh {BASE}")
print(f"\n  raw/ 总计: {total}")

ssh.close()
