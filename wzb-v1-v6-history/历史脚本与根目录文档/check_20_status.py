import paramiko

NAS = "REDACTED_NAS_HOST"
USER = "REDACTED_USER"
PASS = "REDACTED_PASSWORD"
LOGDIR = "NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs"

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(NAS, username=USER, password=PASS, timeout=15)

def r(cmd, t=8):
    try:
        i, o, e = ssh.exec_command(cmd, timeout=t)
        return o.read().decode('utf-8', errors='replace').strip()
    except:
        return "(timeout)"

names = [
    "fma_large","jamendo","musicnet","openmusic","nanomusic","audioset_sl",
    "sc_python","codealpaca_v1","leetcode_contests","codegeex_qa","dracula_code",
    "mms_asr","mms_tts","commonvoice17","wenetspeech","keti_korean",
    "singlish_asr","cn_speech_v2","ljspeech_hf","musan_train"
]

print("20个新任务状态:\n")
for n in names:
    log = r(f"tail -2 {LOGDIR}/hf_{n}.log 2>/dev/null")
    if "[DONE]" in (log or ""):
        print(f"  ✅ {n}")
    elif "[ERROR]" in (log or ""):
        err = [l for l in (log or "").split('\n') if '[ERROR]' in l]
        short = err[0].split('] ')[-1][:80] if err else "?"
        # 判断错误类型
        if "Repository" in short or "404" in short:
            icon = "🔴 Repo不存在"
        elif "401" in short or "403" in short:
            icon = "🔒 需认证"
        elif "gated" in short:
            icon = "🔒 Gated"
        else:
            icon = f"❌ {short[:60]}"
        print(f"  {icon}  {n}")
    elif "[START]" in (log or ""):
        sz = r(f"wc -c < {LOGDIR}/hf_{n}.log 2>/dev/null")
        print(f"  ⏳ {n} (log={sz}B)")
    else:
        print(f"  ❓ {n} (无日志)")

# vctk_zero 是已知在跑的
print(f"\n--- vctk_zero ---")
vlog = r(f"tail -3 {LOGDIR}/hf_vctk_zero.log 2>/dev/null")
print(f"  {vlog}")

ssh.close()
