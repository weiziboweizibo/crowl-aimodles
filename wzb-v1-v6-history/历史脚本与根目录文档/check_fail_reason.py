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

def r(cmd, t=30):
    i, o, e = ssh.exec_command(cmd, timeout=t)
    return o.read().decode('utf-8', errors='replace').strip()

print("=" * 70)
print("🔍 检查失败原因 + 用真实有效数据集重启")
print("=" * 70)

# 1. 看几个典型失败日志
print("\n--- 典型失败日志样例 ---")
for name in ["fma_large", "belle_train", "sc_python", "mms_tts", "nanomusic"]:
    log = r(f"cat {LOGDIR}/hf_{name}.log 2>/dev/null")
    print(f"\n  [{name}]:")
    print(f"  {log[:300] if log else '(空/无日志)'}")

# 2. 手动测试一个简单数据集看看hf-mirror是否正常
print("\n--- 测试hf-mirror连通性 ---")
test_result = r("/usr/bin/python3 -c \"from huggingface_hub import list_datasets; print(list(list_datasets(search='wikitext', limit=3)))\" 2>&1 | head -5")
print(f"  {test_result}")

ssh.close()
