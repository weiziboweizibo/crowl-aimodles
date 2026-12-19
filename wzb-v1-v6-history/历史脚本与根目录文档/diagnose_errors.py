import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

def r(cmd, timeout=30):
    try:
        i, o, e = ssh.exec_command(cmd, timeout=timeout)
        return o.read().decode('utf-8', errors='replace').strip()
    except Exception as ex:
        return f"ERR: {ex}"

LOGDIR = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/../nas_download_scripts/logs"

print("=" * 70)
print("ERROR DIAGNOSIS -", time.strftime('%H:%M:%S'))
print("=" * 70)

# Check latest errors from v2 tasks
print("\n[1] 最新HF任务错误日志:")
for name in ["sc_python_v2","esc50_v2","ljspeech_v2","urbansound_v2","cp_v2"]:
    logfile = f"{LOGDIR}/hf_{name}.log"
    out = r(f"tail -5 '{logfile}' 2>/dev/null", timeout=10)
    print(f"\n   [{name}]:")
    if out:
        for line in out.split('\n'):
            print(f"      {line[:150]}")
    else:
        print("      (无日志)")

# Check wget errors
print("\n[2] Wget下载错误:")
for name in ["ljspeech","vctk_corpus","aishell3","cv13"]:
    logfile = f"/tmp/wget2_{name}.log"
    out = r(f"cat '{logfile}' 2>/dev/null", timeout=5)
    print(f"   [{name}]: {out[:200] if out else '(empty)'}")

# Test network connectivity
print("\n[3] 网络连接测试:")
tests = [
    ("ping", "ping -c 2 -W 3 8.8.8.8 2>&1 | tail -1"),
    ("hf-mirror", "curl -sI --connect-timeout 5 https://hf-mirror.com 2>&1 | head -3"),
    ("github", "curl -sI --connect-timeout 5 https://github.com 2>&1 | head -3"),
    ("openslr", "curl -sI --connect-timeout 5 https://www.openslr.org 2>&1 | head -3"),
]
for label, cmd in tests:
    out = r(cmd, timeout=15)
    print(f"   {label}: {out[:120]}")

# Test a simple huggingface_hub import
print("\n[4] 测试huggingface_hub是否可用:")
test_cmd = """python3 -c "
import os
os.environ['HF_ENDPOINT']='https://hf-mirror.com'
os.environ['HF_HUB_ENABLE_HF_TRANSFER']='0'
from huggingface_hub import HfApi
api = HfApi()
try:
    info = api.dataset_info('ashraq/esc50-split')
    print(f'OK: {info.id}, size={info.size_on_disk}')
except Exception as e:
    print(f'ERR: {e}')
" 2>&1"""
out = r(test_cmd, timeout=30)
print(f"   {out[:300]}")

ssh.close()
