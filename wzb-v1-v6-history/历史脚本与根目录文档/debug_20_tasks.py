import paramiko

NAS = "REDACTED_NAS_HOST"
USER = "REDACTED_USER"
PASS = "REDACTED_PASSWORD"
LOGDIR = "NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs"

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(NAS, username=USER, password=PASS, timeout=15)

def r(cmd, t=15):
    try:
        i, o, e = ssh.exec_command(cmd, timeout=t)
        return o.read().decode('utf-8', errors='replace').strip()
    except Exception as ex:
        return f"ERR:{ex}"

# 手动运行一个新任务看完整输出
print("=== 手动测试 fma_large 完整输出 ===\n")
test_output = r("cd /tmp && timeout 30 /usr/bin/python3 NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/dl_fma_large.py 2>&1; echo EXIT_CODE=$?")
print(test_output[:1500] if test_output else "(无输出)")

# 测试另一个
print("\n=== 手动测试 sc_python 完整输出 ===\n")
test2 = r("cd /tmp && timeout 30 /usr/bin/python3 NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/dl_sc_python.py 2>&1; echo EXIT_CODE=$?")
print(test2[:1500] if test2 else "(无输出)")

# 测试 mms_asr
print("\n=== 手动测试 mms_asr 完整输出 ===\n")
test3 = r("cd /tmp && timeout 30 /usr/bin/python3 NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/dl_mms_asr.py 2>&1; echo EXIT_CODE=$?")
print(test3[:1500] if test3 else "(无输出)")

# 内存检查
print("\n=== 内存状态 ===")
mem = r("free -h")
print(mem)

# 检查hf-mirror是否可达
print("\n=== hf-mirror连通性 ===")
curl_test = r("timeout 5 curl -s -o /dev/null -w '%{http_code}' https://hf-mirror.com/api/models 2>&1")
print(f"  hf-mirror API: HTTP {curl_test}")

ssh.close()
