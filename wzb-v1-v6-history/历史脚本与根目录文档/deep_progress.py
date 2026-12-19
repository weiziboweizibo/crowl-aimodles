import paramiko

NAS = "REDACTED_NAS_HOST"
USER = "REDACTED_USER"
PASS = "REDACTED_PASSWORD"
BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw"
LOGDIR = f"{BASE}/../nas_download_scripts/logs"

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(NAS, username=USER, password=PASS, timeout=15)

def r(cmd, t=8):
    try:
        i, o, e = ssh.exec_command(cmd, timeout=t)
        return o.read().decode('utf-8', errors='replace').strip()
    except:
        return "(timeout)"

print("=" * 70)
print(f"📊 深度进度检查 — 真实数据")
print("=" * 70)

# ===== 1. 所有活跃进程 =====
print("\n【1】所有下载进程:")
all_procs = r("ps aux | grep 'dl_' | grep python3 | grep -v grep")
if all_procs:
    for line in all_procs.split('\n'):
        p = line.split()
        if len(p) >= 11:
            name = p[11].split('/')[-1].replace('dl_','').replace('.py','')
            print(f"  🔄 PID={p[1]} CPU={p[2]}% MEM={p[3]}% → {name}")
else:
    print("  (无)")

# ===== 2. 21个新任务的详细日志状态 =====
print("\n【2】21个补齐任务的详细状态:")
new_tasks = [
    ("fma_large", "a_music/fma_large"),
    ("jamendo", "a_music/jamendo_audio"),
    ("musicnet", "a_music/musicnet"),
    ("openmusic", "a_music/openmusic"),
    ("nanomusic", "a_music/nanomusic"),
    ("audioset_sl", "a_music/audioset_sl"),
    ("sc_python", "c_code/sc_python"),
    ("codealpaca_v1", "c_code/codealpaca_v1"),
    ("leetcode_contests", "c_code/leetcode_contests"),
    ("codegeex_qa", "c_code/codegeex_qa"),
    ("dracula_code", "c_code/dracula_code"),
    ("mms_asr", "d_dialects/mms_asr"),
    ("mms_tts", "d_dialects/mms_tts"),
    ("commonvoice17", "d_dialects/commonvoice17"),
    ("wenetspeech", "d_dialects/wenetspeech"),
    ("keti_korean", "d_dialects/keti_korean"),
    ("singlish_asr", "d_dialects/singlish_asr"),
    ("cn_speech_v2", "d_dialects/cn_speech_v2"),
    ("ljspeech_hf", "a2_tts_parallel/ljspeech_hf"),
    ("musan_train", "a2_tts_parallel/musan_train"),
    ("vctk_zero", "a2_tts_parallel/vctk_zero"),
]

done_count = 0
err_count = 0
running_count = 0
empty_count = 0

for name, path in new_tasks:
    # 检查目录是否有文件(用find -maxdepth 2)
    file_check = r(f"find '{BASE}/{path}' -maxdepth 2 -type f -size +1M 2>/dev/null | head -1")
    
    # 检查日志最后几行
    last_lines = r(f"tail -3 {LOGDIR}/hf_{name}.log 2>/dev/null")
    
    # 判断状态
    has_files = bool(file_check) and len(file_check) > 5 and file_check != "(timeout)"
    is_done = "[DONE]" in (last_lines or "")
    is_err = "[ERROR]" in (last_lines or "")
    
    # 目录大小(快速)
    dir_sz = r(f"du -sh '{BASE}/{path}' 2>/dev/null | cut -f1")
    
    if is_done:
        status = "✅DONE"
        done_count += 1
    elif is_err:
        err_msg = [l for l in (last_lines or "").split('\n') if '[ERROR]' in l]
        short = err_msg[0].split('] ')[-1][:60] if err_msg else "?"
        if "401" in short or "403" in short or "gated" in short or "private" in short or "auth" in short.lower():
            status = f"🔒{short[:40]}"
        elif "404" in short or "not found" in short.lower():
            status = f"🔴{short[:40]}"
        else:
            status = f"❌{short[:40]}"
        err_count += 1
    elif has_files:
        status = f"🟢有文件({dir_sz})"
        running_count += 1
    else:
        # 可能正在下但还没写完文件，或已失败无输出
        log_sz = r(f"wc -c < {LOGDIR}/hf_{name}.log 2>/dev/null")
        if log_sz and int(log_sz) > 200:  # 有START+Warning说明在跑
            status = f"⏳下载中(log={log_sz}B)"
            running_count += 1
        else:
            status = f"⬚空({dir_sz})"
            empty_count += 1
    
    print(f"  {status:45s} {name:20s} [{dir_sz}]")

# ===== 3. 原始6个大任务的状态 =====
print("\n【3】原始6个大任务状态:")
big_tasks = [
    ("fineweb", "b_text/fineweb"),
    ("fineweb_edu", "b_text/fineweb_edu"),
    ("c4_clean", "b_text/c4_clean"),
    ("pile_dedup", "b_text/pile_dedup"),
    ("pile_uncopyrighted", "b_text/pile_uncopyrighted"),
    ("fleurs_v2", "d_dialects/fleurs_v2"),
]

for name, path in big_tasks:
    dir_sz = r(f"du -sh '{BASE}/{path}' 2>/dev/null | cut -f1")
    last = r(f"tail -1 {LOGDIR}/hf_{name}.log 2>/dev/null")
    is_running = name in (all_procs or "")
    icon = "🟢" if is_running else "✅" if "[DONE]" in (last or "") else "⚠️"
    print(f"  {icon} {name:20s} {dir_sz:>10s}  {'运行中' if is_running else last[-60:] if last else ''}")

# ===== 4. 磁盘 =====
disk = r("df -h NAS_VOLUME/ | tail -1")
print(f"\n💾 {disk}")

# ===== 5. 总结 =====
print(f"\n{'='*70}")
print(f"📊 21个补齐任务统计:")
print(f"   ✅ 完成:   {done_count}")
print(f"   🟢 有文件/下载中: {running_count}")
print(f"   ❌ 失败:   {err_count}")
print(f"   ⬚ 空:     {empty_count}")
print(f"{'='*70}")

ssh.close()
