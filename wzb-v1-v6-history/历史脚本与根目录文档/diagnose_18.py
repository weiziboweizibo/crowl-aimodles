import paramiko

NAS = "REDACTED_NAS_HOST"
USER = "REDACTED_USER"
PASS = "REDACTED_PASSWORD"
LOGDIR = "NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs"

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(NAS, username=USER, password=PASS, timeout=15)

def r(cmd, t=10):
    try:
        i, o, e = ssh.exec_command(cmd, timeout=t)
        return o.read().decode('utf-8', errors='replace').strip()
    except:
        return "(timeout)"

# 检查: 脚本文件是否存在 + 日志是否存在 + 内容
print("逐个诊断18个'无日志'任务:\n")

names = ["fma_large","jamendo","musicnet","openmusic","nanomusic","audioset_sl",
         "sc_python","codealpaca_v1","leetcode_contests","codegeex_qa","dracula_code",
         "mms_asr","mms_tts","wenetspeech","keti_korean",
         "singlish_asr","cn_speech_v2","ljspeech_hf","musan_train"]

for n in names:
    py_exists = r(f"test -f {LOGDIR}/dl_{n}.py && echo yes || echo no")
    log_exists = r(f"test -f {LOGDIR}/hf_{n}.log && echo yes || echo no")
    log_sz = r(f"wc -c < {LOGDIR}/hf_{n}.log 2>/dev/null")
    
    status = ""
    if log_exists == "yes" and log_sz and int(log_sz) > 0:
        content = r(f"cat {LOGDIR}/hf_{n}.log 2>/dev/null")
        status = content[:120]
    elif py_exists == "no":
        status = "⚠️ 脚本文件不存在!"
    else:
        # 尝试直接运行看报什么错
        test_run = r(f"/usr/bin/python3 {LOGDIR}/dl_{n}.py 2>&1 | head -3")
        status = f"直接运行结果: {test_run[:100]}"
    
    print(f"  [{n}] py={py_exists} log={log_exists}({log_sz}B)")
    if status:
        print(f"         → {status}")

ssh.close()
