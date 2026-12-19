import paramiko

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
print("🗑️ D方言/超量数据 清理分析 — 对照计划文档")
print("=" * 70)

# 计划规格
print("\n【计划规格】Phase-D 总计 = 150GB")
print("  D1 中文方言   = 80GB (粤语21+吴语4+川渝11+闽南5+湘赣9+北方9+其他5)")
print("  D2 多语言补充 = 50GB (南亚12+东南亚10+东欧8+西欧8+中东6+非洲4+美洲2)")
print("  D3 特殊场景   = 20GB (儿童3+老年2+歌唱5+情感3+噪声4+耳语3)")

# 列出d_dialects所有子目录及大小
print("\n【实际数据】d_dialects 子目录:")
ddir = f"{BASE}/d_dialects"

# 用逐个du方式(避免for循环超时)
subdirs_raw = r(f"ls -d {ddir}/*/ 2>/dev/null | xargs -I{{}} basename {{}}")
all_subdirs = [s for s in subdirs_raw.split('\n') if s.strip()]

dir_sizes = []
for sd in all_subdirs[:50]:  # 最多查50个
    full_path = f"{ddir}/{sd}"
    sz_b = r(f"du -sb '{full_path}' 2>/dev/null | cut -f1")
    try:
        sz_gb = int(sz_b) / 1073741824 if sz_b.isdigit() else 0
    except:
        sz_gb = 0
    dir_sizes.append((sd, sz_gb, sz_b))

# 按大小排序
dir_sizes.sort(key=lambda x: -x[1])

total_d_gb = sum(x[1] for x in dir_sizes)

print(f"\n  共 {len(dir_sizes)} 个子目录, 合计 {total_d_gb:.1f} GB ({total_d_gb/1024:.1f} TB)")
print(f"\n  {'目录名':45s} {'大小':>10s}  {'建议':>6s}")
print(f"  {'─'*65}")

for name, gb, b in dir_sizes:
    # 根据计划判断优先级
    # 高优先级(计划内): voxpopuli, fleurs, commonvoice17, expresso, wenetspeech, chinese_speech
    low_priority_names = [
        # 超大的非核心方言数据
        ("voxpopuli", "⚠️超大(628G),远超D1全部80G预算", "可删或压缩"),
        ("fleurs_v2", "⚠️与fleurs重复", "删旧版"),
        ("fleurs", "✅保留(多语言语音)", ""),
        ("commonvoice17", "✅保留(D2多语言)", ""),
        ("commonvoice17_v2", "⚠️重复", "删"),
        ("mms_tts", "⚠️超大,超出D2预算", "考虑删"),
        ("mms_asr", "⚠️超大,超出D2预算", "考虑删"),
        ("polyai_mts", "⚠️低优先级TTS", "可删"),
        ("polyai_mts_v2", "⚠️重复", "删"),
        ("expresso_v2", "⚠️与expresso重复", "删"),
        ("expresso_v4", "⚠️重复v4", "删"),
        ("expresso", "✅保留(D3情感)", ""),
        ("chinese_speech_v2", "⚠️重复", "删旧版"),
        ("chinese_speech", "✅保留(D1中文)", ""),
        ("chinese_special", "✅保留(D1特殊)", ""),
        ("cn_speech_v2", "⚠️重复", "删"),
        ("cn_speech", "⚠️重复", "删"),
        ("wenet_v2", "⚠️重复", "删旧版"),
        ("wenetspeech", "✅保留(D1西南官话)", ""),
        ("keti_korean", "⚠️D2亚洲但偏小众", "可删"),
        ("keti_kor_v2/v3", "⚠️重复", "删"),
        ("korean_emotion", "⚠️D3边缘", "可删"),
        ("kor_emot_v2", "⚠️重复", "删"),
        ("zeroth_korean_v2/v3", "⚠️D2边缘", "可删"),
        ("singlish_asr", "⚠️D2边缘", "可删"),
        ("singlish_v2", "⚠️重复", "删"),
        ("bengali_asr", "✅保留(D2南亚)", ""),
        ("bengali_v3/v4", "⚠️重复", "删"),
        ("hcvdb", "⚠️D2东南亚(越南)", "可留可删"),
        ("csrc", "✅保留(D1中文情感)", ""),
        ("cmu_arctic_v2", "⚠️英语TTS放A2更合适", "移到A2或删"),
        ("ravdess_v2/v3", "⚠️重复", "只留一个"),
        ("ravdess", "✅保留(D3情感)", ""),
        ("urban_sound_v2", "⚠️重复", "删"),
        ("urban_sound_8k", "✅保留(A3环境音→应移到a_music)", ""),
        ("gsc_v2", "⚠️重复", "删"),
        ("gsc", "✅保留(A3→移到a_music)", ""),
        ("voxceleb_v2", "⚠️D3边缘", "可删"),
        ("voxceleb1", "⚠️D3边缘", "可删"),
        ("islp", "⚠️D2低资源", "可删"),
        ("bengali_asr_v2", "⚠️重复", "删"),
    ]
    
    suggestion = ""
    action = ""
    for pat, sug, act in low_priority_names:
        if pat.lower() in name.lower():
            suggestion = sug
            action = act
            break
    
    if not suggestion:
        if gb < 0.5:
            suggestion = "极小"
            action = "可删"
        elif gb > 100:
            suggestion = f"⚠️超大{gb:.0f}G"
            action = "重点审查"
        elif "_v2" in name or "_v3" in name or "_v4" in name or "_v5" in name:
            suggestion = "重复版本"
            action = "可删"
        else:
            suggestion = ""
            action = ""
    
    bar = ""
    if gb >= 10:
        bar_len = min(int(gb / 10), 25)
        bar = "█" * bar_len
    
    print(f"  {name:42s} {gb:>8.1f}GB {bar}  {action}")

# 统计可删除的
print(f"\n{'='*70}")
print("📊 清理建议汇总:")

# 分类统计
keep_total = 0
del_total = 0
review_total = 0

for name, gb, b in dir_sizes:
    is_dup = any(p in name for p in ["_v2","_v3","_v4","_v5"])
    is_huge = gb > 200 and name not in ["voxpopuli","fleurs","fleurs_v2"]
    
    if is_dup:
        del_total += gb
    elif is_huge:
        review_total += gb
    else:
        keep_total += gb

print(f"  ✅ 建议保留:     {keep_total:.1f} GB")
print(f"  🗑️ 可直接删(重复): {del_total:.1f} GB")
print(f"  ⚠️ 需审查(超大): {review_total:.1f} GB")

potential_free = del_total + review_total * 0.7  # 审查的70%可能删
print(f"\n  💰 预计可释放: ~{potential_free:.0f} GB ({potential_free/1024:.1f} TB)")

disk = r("df -h NAS_VOLUME/ | tail -1")
print(f"\n💾 当前磁盘: {disk}")
after_free = 1.69 + potential_free/1024  # 当前剩余1.69TB
print(f"   清理后预计剩余: ~{after_free:.1f} TB")

ssh.close()

print(f"\n{'='*70}")
print("💡 执行命令示例:")
print("   运行 cleanup_excess.py 将自动执行清理")
print("=" * 70)
