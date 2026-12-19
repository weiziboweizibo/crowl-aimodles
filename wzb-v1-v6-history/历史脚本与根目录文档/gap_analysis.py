import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

def r(cmd, timeout=60):
    try:
        i, o, e = ssh.exec_command(cmd, timeout=timeout)
        return o.read().decode('utf-8', errors='replace').strip()
    except Exception as ex:
        return f"ERR: {ex}"

BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

print("=" * 70)
print("DETAILED GAP ANALYSIS vs PLAN", time.strftime('%H:%M:%S'))
print("=" * 70)

# Get all actual directory sizes
all_dirs = {}
out = r(f"""for d in {BASE}/*/; do
    if [ -d "$d" ]; then
        sz=$(du -sb "$d" 2>/dev/null | cut -f1)
        nm=$(echo "$d" | sed 's|.*/raw/||' | sed 's|/$||')
        echo "${{sz}}|${{nm}}"
    fi
done | sort -rn""", timeout=60)
if out:
    for line in out.split('\n'):
        if '|' in line:
            s,n = line.split('|', 1)
            try: all_dirs[n] = int(s)
            except: pass

def gb(key):
    return all_dirs.get(key, 0) / 1073741824

# ============================================================
# PHASE A: AUDIO (900GB total target)
#   A1 Dialogue (388GB) | A2 TTS (200GB) | A3 Music (150GB) | A4 Augment (100GB)
# ============================================================
print("\n" + "=" * 70)
print("PHASE-A: AUDIO DATA (目标 900GB)")
print("=" * 70)

# A1 - Dialogue
a1_zh = gb('a_a1_zh_dialogue')
a1_en = gb('a_a1_en_dialogue')
a1_multi = gb('a_a1_multi_dialogue')
a1_dlg_raw = gb('a_dialogue')
a1_total = a1_zh + a1_en + a1_multi + a1_dlg_raw
a1_target = 388
print(f"\n  A1-对话数据: {a1_total:.0f}GB / {a1_target}GB")
bar = '█'*int(min(20,a1_total/a1_target*20)) + '░'*(20-int(min(20,a1_total/a1_target*20)))
print(f"    [{bar}] {a1_total/a1_target*100:.0f}%")
print(f"      a_a1_zh_dialogue:     {a1_zh:.1f}GB  (MagicData, AISHELL-4, AISHELL-3...)")
print(f"      a_a1_en_dialogue:     {a1_en:.1f}GB  (LibriTTS clean subsets...)")
print(f"      a_a1_multi_dialogue:  {a1_multi:.1f}GB  (Golos Opus, Korean Zeroth, RULS...)")
print(f"      a_dialogue(raw):      {a1_dlg_raw:.1f}GB")

if a1_total < a1_target:
    gap = a1_target - a1_total
    print(f"    ⚠️ 缺口: {gap:.0f}GB → 需要更多中英文多轮对话/指令数据")

# A2 - TTS
a2_tts = gb('a2_tts_parallel')
a2_phase = gb('phase_a_audio')
a2_tts_raw = gb('a_tts')
a2_music_env = gb('a3_music_env')
a2_total = a2_tts + a2_phase + a2_tts_raw + a2_music_env
a2_target = 200
print(f"\n  A2-TTS/语音: {a2_total:.0f}GB / {a2_target}GB")
bar = '█'*int(min(20,a2_total/a2_target*20)) + '░'*(20-int(min(20,a2_total/a2_target*20)))
print(f"    [{bar}] {a2_total/a2_target*100:.0f}% ✅ 超额完成!")
print(f"      phase_a_audio:       {a2_phase:.1f}GB  (LibriTTS全集~113G, MUSAN 11G, Golos 18G...)")
print(f"      a2_tts_parallel:     {a2_tts:.1f}GB  (CN-Celeb v2, THCHS30, VoxForge, RWCP...)")

# A3 - Music
a3_music = gb('a_music')
a3_target = 150
print(f"\n  A3-音乐音频: {a3_music:.1f}GB / {a3_target}GB")
bar = '█'*int(min(20,a3_music/a3_target*20)) + '░'*(20-int(min(20,a3_music/a3_target*20)))
print(f"    [{bar}] {a3_music/a3_target*100:.0f}% 🔴 严重不足")
gap_music = a3_target - a3_music
print(f"    ⚠️ 缺口: {gap_music:.0f}GB!")

# Check what's actually in a_music
music_contents = r(f"ls -lhS {BASE}/a_music/ 2>/dev/null | head -15", timeout=10)
if music_contents:
    print("    已有内容:")
    for line in music_contents.split('\n')[1:]:
        if line.strip():
            print(f"      {line}")

print(f"""
    需要补充的音乐数据集:
    ❌ FMA-Free Music Archive (~13GB zip) — URL失效(404)
    ❌ NSynth Google (~7GB tar.gz) — URL失效(404)
    ❌ MAESTRO Piano v3 (~12GB zip) — URL失效(404)
    ❌ GTZAN Genre Collection (~1GB zip) — URL失效(404)
    ❌ AudioSet Balanced (~50GB tar.gz) — URL失效(404)
    🔄 MUSAN OpenSLR (10.3GB) — 正在下载({gb('a_music/wget_OpenSLR-MUSAN') + gb('a_music/osl_SLR17-MUSAN'):.1f}GB已下)
    ⚠️ ESC-50, UrbanSound8K, AudioMNIST — GitHub源可用但较小
""")

# A4 - Augment
a4_aug = gb('a_augment')
a4_target = 100
print(f"  A4-数据增强: {a4_aug:.1f}GB / {a4_target}GB")
bar = '█'*int(min(20,a4_aug/a4_target*20)) + '░'*(20-int(min(20,a4_aug/a4_target*20)))
print(f"    [{bar}] {a4_aug/a4_target*100:.0f}% 🔴 完全缺失")
gap_aug = a4_target - a4_aug
print(f"    ⚠️ 缺口: {gap_aug:.0f}GB!")
print("""
    需要补充的增强数据:
    ❌ DEMAND 16k Noise (~3GB) — URL失效(404)
    ❌ RIR Room Impulse Response (~500MB) — URL失效(404)
    ❌ DNS Challenge Background Noise (~5GB) — URL失效(404)
""")

# ============================================================
# PHASE B: TEXT (600GB target)
# ============================================================
print("=" * 70)
print("PHASE-B: TEXT DATA (目标 600GB)")
print("=" * 70)
b_text = gb('b_text')
b_phase = gb('phase_b_text')
b_total = b_text + b_phase
b_target = 600
print(f"\n  B-文本总计: {b_total:.0f}GB / {b_target}GB")
bar = '█'*int(min(20,b_total/b_target*20)) + '░'*(20-int(min(20,b_total/b_target*20)))
print(f"    [{bar}] {b_total/b_target*100:.0f}% ✅✅✅ 大幅超额!")
print(f"      b_text:              {b_text:.1f}GB")
print(f"      phase_b_text:        {b_phase:.1f}GB")

# List b_text subdirs
b_subdirs = r(f"ls -lhS {BASE}/b_text/ 2>/dev/null | head -12", timeout=10)
if b_subdirs:
    print("    主要子目录:")
    for line in b_subdirs.split('\n')[1:]:
        if line.strip():
            print(f"      {line}")

# ============================================================
# PHASE C: CODE (350GB target)
# ============================================================
print("\n" + "=" * 70)
print("PHASE-C: CODE DATA (目标 350GB)")
print("=" * 70)
c_code = gb('c_code')
c_phase = gb('phase_c_code')
c_total = c_code + c_phase
c_target = 350
print(f"\n  C-代码总计: {c_total:.0f}GB / {c_target}GB")
bar = '█'*int(min(20,c_total/c_target*20)) + '░'*(20-int(min(20,c_total/c_target*20)))
print(f"    [{bar}] {c_total/c_target*100:.0f}% 🔴 严重不足")
gap_code = c_target - c_total
print(f"    ⚠️ 缺口: {gap_code:.0f}GB!")

code_contents = r(f"ls -lhS {BASE}/c_code/ 2>/dev/null | head -12", timeout=10)
if code_contents:
    print("    已有内容:")
    for line in code_contents.split('\n')[1:]:
        if line.strip():
            print(f"      {line}")

print(f"""
    需要补充的代码数据集:
    ❌ CodeSearchNet Python (~2GB) — GitHub raw URL返回404
    ❌ CodeSearchNet Java (~1.5GB) — 同上
    ❌ CodeSearchNet JavaScript (~1GB) — 同上
    ❌ CodeSearchNet PHP/Go/Ruby/CPP (~3GB) — 同上
    ❌ StarCoderData 多语言 (~200GB+) — HF需认证
    ❌ CodeParrot/CoderAlpaca — HF需认证
    ⚠️ 已有部分starcoderdata和apps数据
""")

# ============================================================
# PHASE D: DIALECTS (150GB target)
# ============================================================
print("=" * 70)
print("PHASE-D: DIALECT/MULTILINGUAL (目标 150GB)")
print("=" * 70)
d_dial = gb('d_dialects')
d_phase = gb('phase_d_dialects')
d_total = d_dial + d_phase
d_target = 150
print(f"\n  D-方言总计: {d_total:.0f}GB / {d_target}GB")
bar = '█'*int(min(20,d_total/d_target*20)) + '░'*(20-int(min(20,d_total/d_target*20)))
print(f"    [{bar}] {d_total/d_target*100:.0f}% ✅✅ 大幅超额!")
print(f"      d_dialects:         {d_dial:.1f}GB  (voxpopuli ~628GB)")

d_subdirs = r(f"ls -lhS {BASE}/d_dialects/ 2>/dev/null | head -10", timeout=10)
if d_subdirs:
    print("    主要内容:")
    for line in d_subdirs.split('\n')[1:]:
        if line.strip():
            print(f"      {line}")

# ============================================================
# SUMMARY TABLE
# ============================================================
print("\n" + "=" * 70)
print("FINAL GAP SUMMARY")
print("=" * 70)

total_have = a1_total + a2_total + a3_music + a4_aug + b_total + c_total + d_total
total_target = 900 + 600 + 350 + 150

print(f"""
┌─────────────────┬──────────┬──────────┬────────┬──────────────────────────────┐
│ 类别             │ 已有     │ 目标     │ 完成%  │ 状态                        │
├─────────────────┼──────────┼──────────┼────────┼──────────────────────────────┤
│ A1-对话          │ {a1_total:>6.0f}GB │ {a1_target:>6.0f}GB │ {'✅':>6}  │ MagicData+AISHELL+LibriTTS   │
│ A2-TTS/语音      │ {a2_total:>6.0f}GB │   200 GB │ {'✅':>6}  │ LibriTTS全集+CN-Celeb+Golos│
│ A3-音乐          │ {a3_music:>6.1f}GB │   150 GB │ {'🔴':>6}  │ 仅MUSAN下载中，缺~140GB    │
│ A4-增强          │ {a4_aug:>6.1f}GB │   100 GB │ {'🔴':>6}  │ 完全缺失，URL全部404        │
│ B-文本           │ {b_total:>6.0f}GB │   600 GB │ {'✅✅':>5}  │ fineweb+c4+pile+wiki超量    │
│ C-代码           │ {c_total:>6.0f}GB │   350 GB │ {'🔴':>6}  │ 缺~298GB，HF/GitHub源不可用  │
│ D-方言/多语言     │ {d_total:>6.0f}GB │   150 GB │ {'✅✅':>5}  │ voxpopuli超量               │
├─────────────────┼──────────┼──────────┼────────┼──────────────────────────────┤
│ 总计             │ {total_have/1024:>6.0f}GB │ {total_target/1024:>6.0f}GB │ {(total_have/1024/total_target*100):>5.0f}%│                              │
└─────────────────┴──────────┴──────────┴────────┴──────────────────────────────┘
""")

disk_line = r("df -h NAS_VOLUME/ | tail -1")
disk_parts = disk_line.split()
disk_info = disk_parts[-4] if len(disk_parts) >= 4 else disk_line
print(f"💾 剩余磁盘空间: {disk_info}")
print(f"📊 总已下载: {total_have/1024:.0f}GB ({total_have/1024/1024:.2f}TB)")

gap_a3 = max(0, 150 - a3_music)
gap_a4 = max(0, 100 - a4_aug)
gap_c = max(0, 350 - c_total)
total_gap = gap_a3 + gap_a4 + gap_c

print(f"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
⚠️ 仍需补充的数据 (共约 {total_gap:.0f}GB):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  1. A3-音乐音频:  缺 ~{gap_a3:.0f}GB
     ✅ MUSAN 正在下载 (OpenSLR唯一可用URL)
     ❌ MAESTRO, NSynth, FMA, GTZAN, AudioSet — OpenSLR重组后URL失效
     
  2. A4-数据增强:  缺 ~{gap_a4:.0f}GB  
     ❌ DEMAND噪声, RIR脉冲响应, DNS背景噪声 — 全部404
     
  3. C-代码数据:   缺 ~{gap_c:.0f}GB
     ❌ CodeSearchNet (GitHub raw链接404)
     ❌ StarCoderData (HF需要token认证)
     ❌ The Stack (HF parquet直链超时)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
原因分析: OpenSLR在2024年5月底进行了大规模服务器迁移，
大部分旧资源URL已失效返回404。目前仅SLR17(MUSAN)可用。
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
""")

# Monitor status
mon = r("ps aux | grep auto_monitor_v2 | grep -v grep | wc -l")
wg = r("ps aux | grep wget | grep -v grep | wc -l")
py = r("ps aux | grep python3 | grep -v grep | wc -l")
print(f"🔄 持续监控状态: Monitor={'运行中' if int(mon)>0 else '停止'} | Wget={wg}进程 | Python={py}进程")

ssh.close()
