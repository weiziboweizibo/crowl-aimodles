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
print("🔍 诊断：为什么所有进程都退出了？")
print("=" * 70)

# 1. 检查最近有活动的日志 (看最后几行)
print("\n--- 最近修改的大日志(说明在跑) ---")
recent_big = r("find " + LOGDIR + " -name 'hf_*.log' -mmin -60 -size +500c -exec ls -lt {} \\; | head -15")
if recent_big:
    for line in recent_big.split('\n'):
        print(f"  {line}")
else:
    print("  (无)")

# 2. 看几个典型的新启动日志的最后内容
print("\n--- 典型日志尾部(看退出原因) ---")
for name in ["fineweb_v2", "sc_python_v2", "fma_v2", "belle_train", "fleurs_v2"]:
    log_content = r(f"tail -5 {LOGDIR}/hf_{name}.log 2>/dev/null")
    sz = r(f"wc -c < {LOGDIR}/hf_{name}.log 2>/dev/null")
    print(f"\n  [{name}] ({sz}B):")
    for l in log_content.split('\n'):
        print(f"    {l}")

# 3. 统计: DONE vs ERROR vs 只有START(卡住)
print("\n--- 全局统计 ---")
total_logs = r("ls " + LOGDIR + "/hf_*.log 2>/dev/null | wc -l")
done_cnt = r("grep -l '\\[DONE\\]' " + LOGDIR + "/hf_*.log 2>/dev/null | wc -l")
err_cnt = r("grep -l '\\[ERROR\\]' " + LOGDIR + "/hf_*.log 2>/dev/null | wc -l")
start_only = 0

all_log_names_raw = r("ls " + LOGDIR + "/hf_*.log 2>/dev/null | xargs -I{} basename {} .log | sed 's/hf_//'")
for n in all_log_names_raw.split('\n'):
    if not n.strip():
        continue
    has_done = r(f"grep -q '\\[DONE\\]' {LOGDIR}/hf_{n}.log 2>/dev/null && echo 1 || echo 0")
    has_err = r(f"grep -q '\\[ERROR\\]' {LOGDIR}/hf_{n}.log 2>/dev/null && echo 1 || echo 0")
    if has_done == "0" and has_err == "0":
        start_only += 1

print(f"  总日志: {total_logs}")
print(f"  ✅ [DONE]: {done_cnt}")
print(f"  ❌ [ERROR]: {err_cnt}")
print(f"  🔄 [只有START,无结果]: {start_only}")

# 4. 看看哪些是"只有START"的 — 这些可能是正在跑的或卡住的
print("\n--- 有START但无DONE/ERROR的(前20个) ---")
stuck_list = []
for n in all_log_names_raw.split('\n'):
    if not n.strip():
        continue
    has_done = r(f"grep -q '\\[DONE\\]' {LOGDIR}/hf_{n}.log 2>/dev/null && echo 1 || echo 0")
    has_err = r(f"grep -q '\\[ERROR\\]' {LOGDIR}/hf_{n}.log 2>/dev/null && echo 1 || echo 0")
    if has_done == "0" and has_err == "0":
        stuck_list.append(n)

for name in stuck_list[:20]:
    last_line = r(f"tail -1 {LOGDIR}/hf_{name}.log 2>/dev/null")
    mod_time = r(f"stat -c '%Y' {LOGDIR}/hf_{name}.log 2>/dev/null")
    import datetime
    if mod_time:
        try:
            ts = datetime.datetime.fromtimestamp(int(mod_time))
            age = (datetime.datetime.now() - ts).total_seconds()
            if age < 120:
                status = "🟢 活跃(<2min)"
            elif age < 600:
                status = "🟡 近期(<10min)"
            else:
                status = f"⚫ 停滞({int(age//60)}min前)"
        except:
            status = "?"
    else:
        status = "?"
    print(f"  {status} {name}: ...{last_line[-80:] if last_line else '(空)'}")

ssh.close()
