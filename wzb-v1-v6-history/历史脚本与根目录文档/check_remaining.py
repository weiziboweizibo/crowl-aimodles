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

def r(cmd, t=20):
    i, o, e = ssh.exec_command(cmd, timeout=t)
    return o.read().decode('utf-8', errors='replace').strip()

print("=" * 70)
print(f"📋 未完成数据清单 — {time.strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 70)

# 1. 活跃进程
print("\n🔄 当前正在下载的:")
active = r("ps aux | grep 'dl_' | grep python3 | grep -v grep")
if active:
    for line in active.split('\n'):
        parts = line.split()
        if len(parts) >= 11:
            name = parts[11].replace('dl_', '').replace('.py', '')
            print(f"  🔄 {name} (PID={parts[1]})")

# 2. 已完成的 (用find + grep -l 限制范围避免超时)
print("\n✅ 已完成的:")
done_cmd = "find " + LOGDIR + " -maxdepth 1 -name 'hf_*.log' -exec grep -l '\\[DONE\\]' {} \\; 2>/dev/null | xargs -I{} basename {} .log | sed 's/hf_//' | sort"
dones = r(done_cmd)
if dones:
    done_list = [x for x in dones.split('\n') if x.strip()]
    print(f"  共 {len(done_list)} 个:")
    for name in done_list:
        print(f"    ✅ {name}")

# 3. 有错误的
print("\n❌ 失败/错误的:")
err_cmd = "find " + LOGDIR + " -maxdepth 1 -name 'hf_*.log' -exec grep -l '\\[ERROR\\]' {} \\; 2>/dev/null | xargs -I{} basename {} .log | sed 's/hf_//' | sort"
errs = r(err_cmd)
if errs:
    err_list = [x for x in errs.split('\n') if x.strip()]
    print(f"  共 {len(err_list)} 个:")
    for name in err_list[:30]:
        # 取错误原因
        reason = r("grep '\\[ERROR\\]' " + LOGDIR + "/hf_" + name + ".log 2>/dev/null | head -1 | sed 's/.*ERROR\\] //' | cut -c1-80")
        print(f"    ❌ {name}: {reason}")
    if len(err_list) > 30:
        print(f"    ... 还有 {len(err_list)-30} 个")

# 4. 有START但无DONE也无ERROR — 可能正在下或卡住
print("\n⏳ 有脚本但状态不明(有START无结果):")
all_logs_raw = r("ls " + LOGDIR + "/hf_*.log 2>/dev/null | xargs -I{} basename {} .log | sed 's/hf_//'")
stuck = []
for n in all_logs_raw.split('\n'):
    if not n.strip():
        continue
    d = r("grep -q '\\[DONE\\]' " + LOGDIR + "/hf_" + n + ".log 2>/dev/null && echo D || echo N")
    e = r("grep -q '\\[ERROR\\]' " + LOGDIR + "/hf_" + n + ".log 2>/dev/null && echo E || echo N")
    s = r("grep -q '\\[START\\]' " + LOGDIR + "/hf_" + n + ".log 2>/dev/null && echo S || echo N")
    if d == "N" and e == "N" and s == "S":
        stuck.append(n)

if stuck:
    print(f"  共 {len(stuck)} 个:")
    for name in stuck:
        sz = r("wc -c < " + LOGDIR + "/hf_" + name + ".log 2>/dev/null")
        mod = r("stat -c '%Y' " + LOGDIR + "/hf_" + name + ".log 2>/dev/null")
        import datetime
        age_str = ""
        if mod:
            try:
                ts = datetime.datetime.fromtimestamp(int(mod))
                mins = (datetime.datetime.now() - ts).total_seconds() / 60
                if mins < 5:
                    age_str = "🟢 活跃"
                elif mins < 60:
                    age_str = f"🟡 {int(mins)}分钟前"
                else:
                    age_str = f"⚫ {int(mins//60)}小时前"
            except:
                pass
        print(f"    ⏳ {name:35s} log={sz}B  {age_str}")

# 5. 检查各Phase目录中实际有数据的子目录 vs 空目录
print("\n📁 各Phase子目录数据情况:")

for phase, path, label in [
    ("a_music", f"{BASE}/a_music", "A3音乐"),
    ("b_text", f"{BASE}/b_text", "B文本"),
    ("c_code", f"{BASE}/c_code", "C代码"),
    ("d_dialects", f"{BASE}/d_dialects", "D方言"),
]:
    total_dirs = r(f"ls -d {path}/*/ 2>/dev/null | wc -l")
    big_dirs = r(f"for d in {path}/*/; do sz=$(du -sb '$d' 2>/dev/null | cut -f1); if [ \"$sz\" -gt 104857600 ]; then echo \"$sz $(basename $d)\"; fi; done | sort -rn | wc -l")
    empty_dirs = r(f"for d in {path}/*/; do sz=$(du -sb '$d' 2>/dev/null | cut -f1); if [ \"$sz\" -lt 1048576 ]; then echo \"$(basename $d)\"; fi; done | wc -l")
    
    total_d = int(total_dirs) if total_dirs.isdigit() else 0
    big_d = int(big_dirs) if big_dirs.isdigit() else 0
    empty_d = int(empty_dirs) if empty_dirs.isdigit() else 0
    
    print(f"\n  [{label}] 总={total_d} 有数据(>100MB)={big_d} 空(<1MB)={empty_d}")
    
    # 列出空目录名
    if empty_d > 0 and empty_d <= 40:
        empty_names = r(f"for d in {path}/*/; do sz=$(du -sb '$d' 2>/dev/null | cut -f1); if [ \"$sz\" -lt 1048576 ]; then echo \"$(basename $d)\"; fi; done | sort")
        if empty_names:
            for en in empty_names.split('\n')[:25]:
                print(f"      ⬚ {en}")

# 磁盘
disk = r("df -h NAS_VOLUME/ | tail -1")
print(f"\n💾 {disk}")

ssh.close()

print("\n" + "=" * 70)
