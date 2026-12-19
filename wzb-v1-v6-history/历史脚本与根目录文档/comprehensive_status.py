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
print("COMPREHENSIVE FINAL STATUS", time.strftime('%H:%M:%S'))
print("=" * 70)

# 1. Process Status
print("\n[1] 进程状态:")
py = r("ps aux | grep python3 | grep -v grep")
wget = r("ps aux | grep wget | grep -v grep")

py_count = len([l for l in py.split('\n') if l.strip()])
wget_count = len([l for l in wget.split('\n') if l.strip()])
print(f"   Python3: {py_count} 进程")
print(f"   Wget: {wget_count} 进程")

if py_count > 0:
    print("   Python进程详情:")
    for line in py.split('\n'):
        if line.strip():
            parts = line.split()
            cmd_short = ' '.join(parts[11:14]) if len(parts) > 11 else ''
            print(f"      PID={parts[1]} ...{cmd_short}...")

if wget_count > 0:
    print("   Wget进程详情:")
    for line in wget.split('\n'):
        if line.strip():
            parts = line.split()
            url_part = ' '.join(parts[15:]) if len(parts) > 15 else ''
            if len(url_part) > 60:
                url_part = url_part[:60] + "..."
            print(f"      PID={parts[1]} {url_part}")

# 2. Phase Data Summary (using faster method)
print("\n[2] 各阶段数据量:")

phases_data = {}
for phase in ['a_music','a_tts','c_code','d_dialects','a_dialogue','a_augment','b_text']:
    out = r(f"du -sb {BASE}/{phase} 2>/dev/null", timeout=20)
    if out and out.split():
        phases_data[phase] = int(out.split()[0])
    else:
        phases_data[phase] = 0

total = sum(phases_data.values())
labels = {
    'a_music': 'A-Music', 'a_tts': 'A-TTS', 'c_code': 'C-Code',
    'd_dialects': 'D-Dialect', 'a_dialogue': 'A-Dialogue',
    'a_augment': 'A-Augment', 'b_text': 'B-Text'
}
targets = {'a_music':150,'a_tts':200,'c_code':350,'d_dialects':150,
           'a_dialogue':388,'a_augment':100,'b_text':600}

for phase, label in labels.items():
    sz = phases_data.get(phase, 0)
    gb = sz / 1073741824
    tgt = targets.get(phase, 0)
    pct = min(100, (sz / (tgt * 1073741824)) * 100) if tgt > 0 else 0
    bar_len = int(pct / 5)
    bar = '█' * bar_len + '░' * (20 - bar_len)
    status = '✅' if pct >= 90 else ('🟡' if pct >= 30 else '🔴')
    print(f"   {status} {label:12s}: {gb:>8.1f} GB / {tgt:>3d}GB [{bar}] {pct:.0f}%")

# 3. Active Downloading Files (>1MB and growing)
print("\n[3] 正在下载的文件(>1MB):")
out = r("""find NAS_VOLUME/科研素材/v42_infinite_dataset/raw/ -type f \\( -name '*.tar.gz' -o -name '*.zip' -o -name '*.bz2' \\) -size +1M 2>/dev/null | while read f; do
    sz=$(stat -c%s "$f" 2>/dev/null)
    fn=$(basename "$f")
    pd=$(dirname "$f" | xargs basename 2>/dev/null || echo "?")
    echo "${sz}|${pd}/${fn}"
done | sort -rn""", timeout=30)

active_files = []
if out:
    for line in out.split('\n'):
        if '|' in line:
            sz_str, fname = line.split('|', 1)
            try:
                sz_b = int(sz_str)
                active_files.append((sz_b, fname))
            except:
                pass

if active_files:
    for sz_b, fn in sorted(active_files, key=lambda x: -x[0])[:15]:
        if sz_b > 1073741824:
            ss = f"{sz_b/1073741824:.2f} GB"
        elif sz_b > 1048576:
            ss = f"{sz_b/1048576:.1f} MB"
        else:
            ss = f"{sz_b/1024:.0f} KB"
        print(f"      {ss:>10}  {fn}")
else:
    print("      (无活跃下载文件)")

# 4. Verified wget log
print("\n[4] 新启动下载日志:")
log_tail = r("tail -10 /tmp/wget_verified.log 2>/dev/null", timeout=5)
if log_tail:
    for line in log_tail.split('\n'):
        if line.strip():
            print(f"      {line[:100]}")

# 5. Disk & Network
disk = r("df -h NAS_VOLUME/ | tail -1")
print(f"\n[5] 磁盘: {disk}")
print(f"[6] 总数据量: {total/1099511627776:.2f} TB ({total/1073741824:.0f} GB)")

s1 = r("cat /proc/net/dev | head -3 | tail -1")
time.sleep(3)
s2 = r("cat /proc/net/dev | head -3 | tail -1")
try:
    p1,p2=s1.split(),s2.split()
    if len(p1)>=10 and len(p2)>=10:
        sp=(int(p2[1])-int(p1[1]))//3
        if sp>1048576:
            print(f"[7] 🌐 ⬇️ {sp/1048576:.1f} MB/s")
        elif sp>1024:
            print(f"[7] 🌐 ⬇️ {sp/1024:.1f} KB/s")
        else:
            print(f"[7] 🌐 ⬇️ {sp} B/s")
except:
    print("[7] 🌐 网速检测失败")

ssh.close()

# Summary
print("\n" + "=" * 70)
print("SUMMARY / 总结:")
print(f"  ✅ 已完成: B-Text(3.89TB), D-Dialect(840GB)")
print(f"  🔄 下载中: LJSpeech, MAESTRO, CommonVoice, LibriTTS, GTZAN")
print(f"  ⚠️ 需要更多: A-Music(7.7/150GB), C-Code(52/350GB)")
print(f"  ❌ 缺失: A-TTS(0GB), A-Dialogue(0GB), A-Augment(0GB)")
print(f"\n  💾 剩余空间: 1.8 TB")
print(f"  📊 总计已下载: {total/1099511627776:.2f} TB")
print("=" * 70)
