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
print("💾 磁盘容量分析 — 精确计算")
print("=" * 70)

# 1. 精确磁盘信息
disk_detail = r("df -B1 NAS_VOLUME/ | tail -1")
print(f"\n原始数据: {disk_detail}")
if disk_detail:
    parts = disk_detail.split()
    if len(parts) >= 5:
        total_b = int(parts[1])
        used_b = int(parts[2])
        free_b = int(parts[3])
        total_tb = total_b / 1099511627776
        used_tb = used_b / 1099511627776
        free_tb = free_b / 1099511627776
        pct = (used_b / total_b) * 100
        print(f"  总容量: {total_tb:.2f} TB ({total_b:,} bytes)")
        print(f"  已使用: {used_tb:.2f} TB ({used_b:,} bytes) — {pct:.1f}%")
        print(f"  剩余:   {free_tb:.2f} TB ({free_b:,} bytes)")

# 2. raw/ 目录精确大小(用du -sb避免超时)
raw_bytes = r(f"du -sb {BASE} 2>/dev/null | cut -f1")
if raw_bytes and raw_bytes.isdigit():
    raw_gb = int(raw_bytes) / 1073741824
    raw_tb = raw_gb / 1024
    print(f"\n  v42_infinite_dataset/raw/: {raw_tb:.2f} TB ({raw_gb:.0f} GB)")
else:
    # du-sb也超时，用各子目录累加
    print("\n  (du -sb 超时，改用子目录估算)")

# 3. 各Phase大小(快速方式)
print("\n📁 各Phase目录占用:")
phase_data = []
for phase, path in [
    ("a_a1_zh_dialogue", "a_a1_zh_dialogue"),
    ("a_a1_en_dialogue", "a_a1_en_dialogue"), 
    ("a_a1_multi_dialogue", "a_a1_multi_dialogue"),
    ("a_music", "a_music"),
    ("a2_tts_parallel", "a2_tts_parallel"),
    ("b_text", "b_text"),
    ("c_code", "c_code"),
    ("d_dialects", "d_dialects"),
]:
    sz_b = r(f"du -sb {BASE}/{path} 2>/dev/null | cut -f1")
    sz_gb = int(sz_b) / 1073741824 if (sz_b or "").isdigit() else 0
    phase_data.append((phase, sz_gb, sz_b))
    
    bar_len = min(int(sz_gb / 50), 40)
    bar = "█" * bar_len + "░" * (40 - bar_len) if bar_len < 40 else "█" * 40
    print(f"  {phase:20s}: {sz_gb:>8.1f} GB  {bar}")

total_phase_gb = sum(x[1] for x in phase_data)
total_phase_tb = total_phase_gb / 1024
print(f"  {'':20s} {'─'*20}")
print(f"  {'合计(仅raw/)':20s}: {total_phase_gb:>8.1f} GB ({total_phase_tb:.2f} TB)")

# 4. NAS上其他大目录
print("\n📂 volume1根目录其他占用:")
other_dirs = r("du -sh NAS_VOLUME/*/ 2>/dev/null | sort -rh | head -15")
if other_dirs:
    for line in other_dirs.split('\n'):
        parts = line.split('\t')
        if len(parts) == 2:
            sz, name = parts
            if "v42_infinite" not in name and "@appstore" not in name:
                print(f"  {sz:>8s}  {name}")

# 5. 排队中的下载任务预估体积
print("\n📥 排队任务预估体积:")
pending_estimates = [
    ("HF大任务(5个)", "fineweb系列+c4+pile+fleurs", "~500GB剩余"),
    ("wget队列", "LJSpeech+VCTK+CV13+AISHELL3+UrbanSound8K+...", "~200-400GB"),
    ("GitHub音乐", "NSynth+AudioCaps+MAESTRO+FSDnoisy18k+FMA+RAVDESS", "~300-500GB"),
]
for src, detail, est in pending_estimates:
    print(f"  📦 {src:20s}: {est:>15s} ({detail})")

# 6. 结论
if 'free_tb' in dir() and free_tb > 0:
    print(f"\n{'='*70}")
    print("📊 结论:")
    remaining_tasks_est_gb = 1500  # 保守估计排队任务约1.5TB
    
    if free_tb * 1024 > remaining_tasks_est_gb:
        print(f"  ✅ 空间充足! 剩余{free_tb:.1f}TB > 预估需求~{remaining_tasks_est_gb/1024:.1f}TB")
        print(f"     下载完成后预计总占用: {(used_tb + remaining_tasks_est_gb/1024):.1f}TB / {total_tb:.1f}TB ({((used_tb + remaining_tasks_est_gb/1024)/total_tb)*100:.0f}%)")
    elif free_tb * 1024 > remaining_tasks_est_gb * 0.6:
        print(f"  ⚠️ 空间偏紧! 剩余{free_tb:.1f}TB vs 需求~{remaining_tasks_est_gb/1024:.1f}TB")
        print(f"     建议: 优先完成核心数据集，跳过低优先级的大文件")
    else:
        print(f"  🔴 空间不足! 剩余{free_tb:.1f}TB < 需求~{remaining_tasks_est_gb/1024:.1f}TB")
        print(f"     建议: 暂停部分低优先级下载，或清理重复/临时文件")
    print(f"{'='*70}")

ssh.close()
