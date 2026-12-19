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
print("🔄 智能重启 — 扫描所有未成功执行的下载")
print("=" * 70)

# 策略:
# 1. 列出所有dl_*.py脚本
# 2. 对应的hf_*.log如果不存在或没有[DONE] → 需要重试
# 3. 但先清理旧日志(避免混淆)，然后重新nohup执行

# Step 1: 获取所有脚本名
all_scripts = r(f"ls {LOGDIR}/dl_*.py 2>/dev/null | xargs -I{{}} basename {{}} .py | sed 's/dl_//'")
script_list = [s for s in all_scripts.split('\n') if s.strip()]
print(f"\n总脚本数: {len(script_list)}")

# Step 2: 分类统计
need_retry = []
already_done = []
has_error = []
no_log_yet = []

for name in script_list:
    log_path = f"{LOGDIR}/hf_{name}.log"
    log_exists = r(f"test -f '{log_path}' && echo yes || echo no") == "yes"
    
    if not log_exists:
        no_log_yet.append(name)
        continue
    
    has_done = r(f"grep -q '\\[DONE\\]' '{log_path}' 2>/dev/null && echo yes || echo no") == "yes"
    has_err = r(f"grep -q '\\[ERROR\\]' '{log_path}' 2>/dev/null && echo yes || echo no") == "yes"
    
    if has_done:
        already_done.append(name)
    elif has_err:
        has_error.append(name)
    else:
        # 有START但无DONE也无ERROR → 可能正在下或卡住
        need_retry.append(name)

print(f"  ✅ 已完成: {len(already_done)}")
print(f"  ❌ 有错误: {len(has_error)}")
print(f"  🔄 需重试(有START但未完成): {len(need_retry)}")
print(f"  📝 无日志: {len(no_log_yet)}")

# Step 3: 对 need_retry + no_log_yet 的，重新启动
to_restart = need_retry + no_log_yet
print(f"\n--- 准备重启 {len(to_restart)} 个任务 ---")

# 先杀掉可能残留的死进程
r("pkill -f 'dl_fineweb' 2>/dev/null; echo 'cleaned old'")

launched_count = 0
max_concurrent = 15  # NAS ARM64 限制并发

for idx, name in enumerate(to_restart):
    if launched_count >= max_concurrent:
        break
    
    py_path = f"{LOGDIR}/dl_{name}.py"
    log_path = f"{LOGDIR}/hf_{name}.log"
    
    # 清空旧日志
    r(f"> '{log_path}' 2>/dev/null")
    
    # 启动
    result = r(f"nohup /usr/bin/python3 '{py_path}' >> '{log_path}' 2>&1 & echo $!")
    pid = result.strip() if result else "?"
    
    if pid and pid.isdigit():
        launched_count += 1
        if launched_count <= 20:
            print(f"  ✅ [{launched_count}] {name} (PID={pid})")
    else:
        print(f"  ⚠️ {name} 启动失败")
    
    time.sleep(0.3)

print(f"\n🚀 已启动 {launched_count} 个并发下载任务")

# Step 4: 等待几秒后验证
time.sleep(5)

procs_after = r("ps aux | grep 'dl_' | grep python3 | grep -v grep | wc -l")
print(f"\n当前活跃进程数: {procs_after}")

# 显示活跃进程
if int(procs_after) > 0:
    print("\n活跃进程:")
    active = r("ps aux | grep 'dl_' | grep python3 | grep -v grep")
    for line in active.split('\n'):
        parts = line.split()
        if len(parts) >= 11:
            print(f"  PID={parts[1]} CPU={parts[2]}% MEM={parts[3]}% → {parts[11].split('/')[-1]}")

# 网络速度
s1 = r("cat /proc/net/dev | grep eth0 || cat /proc/net/dev | grep bond0 || cat /proc/net/dev | grep enp | head -1")
time.sleep(3)
s2 = r("cat /proc/net/dev | grep eth0 || cat /proc/net/dev | grep bond0 || cat /proc/net/dev | grep enp | head -1")
try:
    p1, p2 = s1.split(), s2.split()
    if len(p1) >= 10 and len(p2) >= 10:
        speed = (int(p2[1]) - int(p1[1])) // 3
        if speed > 1048576:
            print(f"\n🌐 ⬇️ {speed/1048576:.1f} MB/s ({speed/8/1000000:.1f} Mbps)")
        elif speed > 1024:
            print(f"\n🌐 ⬇️ {speed/1024:.0f} KB/s")
except:
    pass

disk = r("df -h NAS_VOLUME/ | tail -1")
raw_sz = r(f"du -sh {BASE}")
print(f"\n💾 {disk}")
print(f"   raw/: {raw_sz}")

ssh.close()

print("\n💡 提示: 剩余任务将在本轮完成后自动继续 (可再次运行本脚本)")
