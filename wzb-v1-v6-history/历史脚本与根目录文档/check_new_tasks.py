import paramiko

NAS = "REDACTED_NAS_HOST"
USER = "REDACTED_USER"
PASS = "REDACTED_PASSWORD"
LOGDIR = "NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs"

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(NAS, username=USER, password=PASS, timeout=15)

def r(cmd, t=10):
    i, o, e = ssh.exec_command(cmd, timeout=t)
    return o.read().decode('utf-8', errors='replace').strip()

print("检查21个新任务的日志:\n")

new_names = [
    "fma_large","jamendo","musicnet","openmusic","nanomusic","audioset_sl",
    "sc_python","codealpaca_v1","leetcode_contests","codegeex_qa","dracula_code",
    "mms_asr","mms_tts","commonvoice17","wenetspeech","keti_korean",
    "singlish_asr","cn_speech_v2","ljspeech_hf","musan_train","vctk_zero"
]

ok_list = []
err_list = []
stuck_list = []

for name in new_names:
    log = r(f"tail -3 {LOGDIR}/hf_{name}.log 2>/dev/null")
    if not log or log == "":
        stuck_list.append(name)
    elif "[DONE]" in log:
        ok_list.append(name)
    elif "[ERROR]" in log:
        err_line = [l for l in log.split('\n') if '[ERROR]' in l]
        err_msg = err_line[0] if err_line else "?"
        short_err = err_msg[:100]
        err_list.append((name, short_err))
    elif "[START]" in log:
        stuck_list.append(name)
    else:
        stuck_list.append(name)

if ok_list:
    print(f"✅ 成功 ({len(ok_list)}):")
    for n in ok_list:
        print(f"   {n}")

if err_list:
    print(f"\n❌ 失败 ({len(err_list)}):")
    for n, msg in err_list:
        print(f"   {n}: {msg}")

if stuck_list:
    print(f"\n⏳ 卡住/无输出 ({len(stuck_list)}):")
    for n in stuck_list:
        sz = r(f"wc -c < {LOGDIR}/hf_{n}.log 2>/dev/null")
        print(f"   {n} (log={sz}B)")

# 检查是否有新进程
all_procs = r("ps aux | grep 'dl_' | grep python3 | grep -v grep | wc -l")
new_procs = r("ps aux | grep 'dl_' | grep python3 | grep -v grep | grep -v 'fineweb\\|pile\\|c4_clean\\|fleurs'")
print(f"\n总活跃: {all_procs}, 新增(非原6个): {len(new_procs.split(chr(10))) if new_procs else 0}")
if new_procs and new_procs != "0":
    for line in new_procs.split('\n'):
        p = line.split()
        if len(p) >= 11:
            print(f"  🔄 {p[11].split('/')[-1]}")

ssh.close()
