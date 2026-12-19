import paramiko

NAS = "REDACTED_NAS_HOST"
USER = "REDACTED_USER"
PASS = "REDACTED_PASSWORD"
LOGDIR = "NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs"

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(NAS, username=USER, password=PASS, timeout=15)

def run(cmd, t=30):
    i, o, e = ssh.exec_command(cmd, timeout=t)
    return o.read().decode('utf-8', errors='replace').strip()

print("=" * 70)
print("🔍 错误日志分析")
print("=" * 70)

# 获取所有ERROR日志
print("\n--- 所有 [ERROR] 日志 ---")
errors = run(f"grep '\\[ERROR\\]' {LOGDIR}/hf_*.log 2>/dev/null")
if errors:
    for line in errors.split('\n')[:40]:
        print(f"  {line}")
else:
    print("  (无错误)")

# 统计各类错误
print("\n--- 错误类型统计 ---")
cmd401 = "grep -c '401\\|Unauthorized\\|authentication\\|token' " + LOGDIR + "/hf_*.log 2>/dev/null | awk -F: '{s+=$2}END{print s+0}'"
error_401 = run(cmd401)
cmd403 = "grep -c '403\\|Forbidden\\|Access denied\\|gated' " + LOGDIR + "/hf_*.log 2>/dev/null | awk -F: '{s+=$2}END{print s+0}'"
error_403 = run(cmd403)
cmd404 = "grep -c '404\\|Not Found' " + LOGDIR + "/hf_*.log 2>/dev/null | awk -F: '{s+=$2}END{print s+0}'"
error_404 = run(cmd404)
cmdlfs = "grep -ci 'lfs\\|large file' " + LOGDIR + "/hf_*.log 2>/dev/null | awk -F: '{s+=$2}END{print s+0}'"
error_lfs = run(cmdlfs)
cmdto = "grep -ci 'timeout\\|Time out\\|Connection' " + LOGDIR + "/hf_*.log 2>/dev/null | awk -F: '{s+=$2}END{print s+0}'"
error_timeout = run(cmdto)
error_other = run(f"grep '\\[ERROR\\]' {LOGDIR}/hf_*.log 2>/dev/null | grep -vi '401\\|403\\|404\\|lfs\\|timeout\\|connection' | wc -l")

print(f"  🔒 401/认证错误: {error_401}")
print(f"  🚫 403/权限拒绝: {error_403}")
print(f"  ❌ 404/未找到: {error_404}")
print(f"  📦 LFS大文件: {error_lfs}")
print(f"  ⏱️ 超时/断连: {error_timeout}")
print(f"  ❓ 其他错误: {error_other}")

# 列出具体哪些数据集失败了
print("\n--- 失败的数据集清单 ---")
failed_cmd = "for f in $(" + "ls " + LOGDIR + "/hf_*.log 2>/dev/null); do if grep -q '\\[ERROR\\]' \"$f\" 2>/dev/null; then basename $f .log | sed 's/hf_//'; fi; done | sort -u"
failed_logs = run(failed_cmd)
if failed_logs:
    for name in failed_logs.split('\n'):
        err_detail = run("grep '\\[ERROR\\]' " + LOGDIR + "/hf_" + name + ".log 2>/dev/null | head -1")
        short_err = err_detail[:120] if err_detail else '?'
        print(f"  ❌ {name}: {short_err}")
else:
    print("  (无失败)")

# 检查正在下载的
print("\n--- 正在下载中的 (有START无DONE无ERROR) ---")
dl_cmd = "for f in $(" + "ls " + LOGDIR + "/hf_*.log 2>/dev/null); do if grep -q '\\[START\\]' \"$f\" && ! grep -q '\\[DONE\\]\\|\\[ERROR\\]' \"$f\"; then basename $f .log | sed 's/hf_//'; fi; done | sort -u"
downloading = run(dl_cmd)
if downloading:
    for name in downloading.split('\n')[:30]:
        print(f"  🔄 {name}")
    cnt = len(downloading.split('\n'))
    if cnt > 30:
        print(f"  ... 还有 {cnt-30} 个")
else:
    print("  (无)")

# 已完成的
print("\n--- 已完成 ✅ ---")
done_cmd = "for f in $(" + "ls " + LOGDIR + "/hf_*.log 2>/dev/null); do if grep -q '\\[DONE\\]' \"$f\"; then basename $f .log | sed 's/hf_//'; fi; done | sort -u"
done_list = run(done_cmd)
if done_list:
    for name in done_list.split('\n'):
        print(f"  ✅ {name}")
else:
    print("  (无)")

ssh.close()
