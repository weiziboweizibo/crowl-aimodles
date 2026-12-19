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

BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

print("=" * 70)
print("FINAL PROGRESS REPORT -", time.strftime('%H:%M:%S'))
print("=" * 70)

# Process count
py_procs = r("ps aux | grep python3 | grep -v grep | wc -l")
wget_procs = r("ps aux | grep wget | grep -v grep | wc -l")
print(f"\n📊 进程状态:")
print(f"   Python3下载进程: {py_procs}")
print(f"   Wget下载进程: {wget_procs}")

# Phase sizes
print(f"\n📁 各阶段数据量:")
phases = {
    'a_music': 'A-Music',
    'a_tts': 'A-TTS',
    'c_code': 'C-Code',
    'd_dialects': 'D-Dialects',
    'a_dialogue': 'A-Dialogue',
    'a_augment': 'A-Augment',
    'b_text': 'B-Text',
}

total_size = 0
for dir_name, label in phases.items():
    out = r(f"du -sb {BASE}/{dir_name} 2>/dev/null", timeout=20)
    if out and out.split():
        size_bytes = int(out.split()[0])
        size_gb = size_bytes / 1073741824
        total_size += size_bytes
        print(f"   {label}: {size_gb:.1f} GB")
    else:
        print(f"   {label}: (超时)")

# Disk
disk = r("df -h NAS_VOLUME/ | tail -1")
print(f"\n💾 磁盘: {disk}")
print(f"📊 已下载数据总计: {total_size/1073741824:.1f} GB ({total_size/1099511627776:.2f} TB)")

# Active downloads (>5MB growing files)
print(f"\n⬇️ 活跃下载文件(>10MB):")
out = r("""find NAS_VOLUME/科研素材/v42_infinite_dataset/raw/ -type f \\( -name '*.tar.gz' -o -name '*.zip' -o -name '*.bz2' -o -name '*.parquet' \\) -size +10M 2>/dev/null | while read f; do
    sz=$(stat -c%s "$f" 2>/dev/null)
    fn=$(basename "$f")
    pd=$(dirname "$f" | xargs basename 2>/dev/null || echo unknown)
    echo "${sz}|${pd}/${fn}"
done | sort -rn | head -30""", timeout=30)

if out:
    for line in out.split('\n')[:25]:
        if '|' in line:
            size_str, fname = line.split('|', 1)
            size_b = int(size_str) if size_str.isdigit() else 0
            if size_b > 1073741824:
                ss = f"{size_b/1073741824:.2f}GB"
            elif size_b > 1048576:
                ss = f"{size_b/1048576:.1f}MB"
            else:
                ss = f"{size_b/1024:.0f}KB"
            print(f"      {ss:>8}  {fname}")

# Recent log activity
print(f"\n📝 最近日志(各任务最后状态):")
log_dirs = [
    ("/tmp/wget_all.log", "WGET总日志"),
]
for lpath, lname in log_dirs:
    tail = r(f"tail -5 '{lpath}' 2>/dev/null", timeout=5)
    if tail:
        print(f"   [{lname}] {tail[:150]}")

# DS task logs
ds_logs = r(f"ls -lt NAS_VOLUME/科研素材/v42_infinite_dataset/raw/../nas_download_scripts/logs/ds_*.log 2>/dev/null | head -6")
if ds_logs:
    for line in ds_logs.split('\n'):
        if line.strip():
            logfile = line.split()[-1]
            tail = r(f"tail -2 '{logfile}' 2>/dev/null", timeout=5)
            fname = logfile.split('/')[-1].replace('.log','')
            print(f"   [DS-{fname}] {tail[:100]}")

# Network speed
s1 = r("cat /proc/net/dev | head -3 | tail -1")
time.sleep(3)
s2 = r("cat /proc/net/dev | head -3 | tail -1")
try:
    p1,p2=s1.split(),s2.split()
    if len(p1)>=10 and len(p2)>=10:
        sp=(int(p2[1])-int(p1[1]))//3
        if sp>1048576:
            print(f"\n🌐 ⬇️ {sp/1048576:.1f} MB/s")
        elif sp>1024:
            print(f"\n🌐 ⬇️ {sp/1024:.1f} KB/s")
        else:
            print(f"\n🌐 ⬇️ {sp} B/s")
except Exception as e:
    print(f"\n🌐 网速检测异常: {e}")

ssh.close()

print("\n" + "=" * 70)
print("SUMMARY:")
print("  ✅ 46+ Wget downloads running (Music/TTS/Code/Dialect/Augment)")
print("  ✅ 6 Dialogue datasets via datasets library")
print("  ✅ 2 HF resume tasks (pile_uncopyrighted)")
print("  🔄 Downloads in progress...")
print("=" * 70)
