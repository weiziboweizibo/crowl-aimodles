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
    except Exception as ex:
        return f"ERR:{ex}"

# 只检查3个典型 + vctk_zero
check = ["fma_large","sc_python","mms_asr","ljspeech_hf","vctk_zero"]
for n in check:
    sz = r(f"wc -c < {LOGDIR}/hf_{n}.log 2>/dev/null")
    content = r(f"cat {LOGDIR}/hf_{n}.log 2>/dev/null | head -5")
    print(f"[{n}] log={sz}B")
    if content:
        for line in content.split('\n'):
            print(f"  {line}")

# 检查py文件语法
print("\n--- 语法检查 ---")
syntax = r("/usr/bin/python3 -m py_compile NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/dl_fma_large.py 2>&1 && echo OK || echo FAIL")
print(f"fma_large.py: {syntax}")

# 直接手动测试一个
print("\n--- 手动测试 fma_large ---")
manual = r("cd /tmp && /usr/bin/python3 -c \"from huggingface_hub import snapshot_download;snapshot_download('dbdm44/fma_large','dataset','/tmp/test_fma',False,True,16)\" 2>&1 | head -5")
print(manual[:300])

# 用正确参数格式再测
print("\n--- 正确参数格式测试 ---")
manual2 = r("cd /tmp && /usr/bin/python3 -c \"from huggingface_hub import snapshot_download;r=snapshot_download(repo_id='dbdm44/fma_large',repo_type='dataset',local_dir='/tmp/test_fma2',local_dir_use_symlinks=False,resume_download=True,max_workers=16);print('OK',r)\" 2>&1 | head -5")
print(manual2[:300])

ssh.close()
