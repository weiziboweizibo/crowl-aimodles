import paramiko
import base64
import time

NAS = "REDACTED_NAS_HOST"
USER = "REDACTED_USER"
PASS = "REDACTED_PASSWORD"
BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw"
LOGDIR = f"{BASE}/../nas_download_scripts/logs"

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(NAS, username=USER, password=PASS, timeout=15)

def r(cmd, t=60):
    i, o, e = ssh.exec_command(cmd, timeout=t)
    return o.read().decode('utf-8', errors='replace').strip()

print("=" * 70)
print("🔧 诊断 + 批量重启所有未启动的下载")
print("=" * 70)

# 1. 检查dl_*.py文件是否存在
print("\n--- 检查 dl_*.py 脚本文件 ---")
py_count = r(f"ls {LOGDIR}/dl_*.py 2>/dev/null | wc -l")
py_list = r(f"ls {LOGDIR}/dl_*.py 2>/dev/null | head -20")
print(f"  总脚本数: {py_count}")
if py_list:
    for line in py_list.split('\n')[:10]:
        print(f"    {line}")

# 2. 检查哪些有START但无DONE/ERROR且log很小的(说明没真正运行)
print("\n--- 未真正运行的下载(有脚本但log<100B) ---")
stuck_cmd = "for f in $(" + "ls " + LOGDIR + "/hf_*.log 2>/dev/null); do "
stuck_cmd += "name=$(basename $f .log | sed 's/hf_//'); "
stuck_cmd += "sz=$(wc -c < '$f' 2>/dev/null); "
stuck_cmd += "if [ $sz -lt 100 ] && grep -q '\\[START\\]' '$f' 2>/dev/null; then echo \"$name $sz\"; fi; done | head -30"
stuck = r(stuck_cmd)
stuck_count = len(stuck.split('\n')) if stuck else 0
print(f"  发现 {stuck_count} 个卡住的下载")

# 3. 核心问题：为什么只有2个进程？
# 可能原因：nohup启动后立即退出，或系统限制并发数
print("\n--- 检查最近创建的py脚本的头部(确认是否有效) ---")
sample_pys = r(f"ls -lt {LOGDIR}/dl_*.py 2>/dev/null | head -5")
print(sample_pys)

# 取一个看看内容是否正确
sample_name = r(f"ls -t {LOGDIR}/dl_*.py 2>/dev/null | head -1 | xargs basename | sed 's/dl_//' | sed 's/.py//'")
if sample_name:
    content = r(f"head -5 {LOGDIR}/dl_{sample_name}.py 2>/dev/null")
    print(f"\n  示例脚本 dl_{sample_name}.py 前5行:")
    print(f"  {content[:300]}")

ssh.close()
