import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

def r(cmd, timeout=60):
    try:
        i, o, e = ssh.exec_command(cmd, timeout=timeout)
        return o.read().decode('utf-8', errors='replace').strip()
    except Exception as ex:
        return f"ERR: {ex}"

BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw"
MONITOR_LOG = "NAS_VOLUME/科研素材/v42_infinite_dataset/monitor.log"

print("=" * 65)
print("LIVE PROGRESS DASHBOARD -", time.strftime('%H:%M:%S'))
print("=" * 65)

# 1. Monitor alive?
pid = r("ps aux | grep auto_monitor | grep -v grep | wc -l")
print(f"\n[Monitor] {'RUNNING' if int(pid)>0 else 'DEAD'} (PID count={pid})")

# 2. Wget processes
wg = r("ps aux | grep wget | grep -v grep")
wg_count = len([l for l in wg.split('\n') if l.strip()])
print(f"[Wget] {wg_count} active processes")
if wg_count > 0:
    print("   Active:")
    for line in wg.split('\n')[:8]:
        if line.strip():
            parts = line.split()
            url_part = ' '.join(parts[15:]) if len(parts) > 15 else ''
            if len(url_part) > 50:
                url_part = url_part[:50] + "..."
            print(f"      PID={parts[1]} {url_part}")

# 3. Python download processes
py_dl = r("ps aux | grep python3 | grep -E '(dl_|ds_)' | grep -v grep | grep -v auto_monitor")
py_count = len([l for l in py_dl.split('\n') if l.strip()])
print(f"\n[Python DL] {py_count} active")

# 4. Latest monitor log (last cycle output)
log_tail = r(f"tail -40 {MONITOR_LOG}", timeout=15)
if log_tail:
    # Only show lines that aren't duplicates
    seen = set()
    print("\n[Latest Monitor Log]:")
    for line in log_tail.split('\n'):
        stripped = line.strip()
        if stripped and stripped not in seen:
            seen.add(stripped)
            print(f"   {stripped}")

# 5. Phase sizes
print("\n[Phase Data Sizes]:")
phases_data = {}
for d in ['a_music','phase_a_audio','c_code','a_augment','b_text','d_dialects',
          'a_a1_zh_dialogue','a_a1_en_dialogue','a_a1_multi_dialogue','a2_tts_parallel']:
    out = r(f"du -sb {BASE}/{d} 2>/dev/null", timeout=20)
    if out and out.split():
        phases_data[d] = int(out.split()[0])

total = sum(phases_data.values())
labels = {
    'a_music':'Music','phase_a_audio':'TTS-Audio','c_code':'Code',
    'a_augment':'Augment','b_text':'B-Text','d_dialects':'D-Dialect',
    'a_a1_zh_dialogue':'A-ZhDlg','a_a1_en_dialogue':'A-EnDlg',
    'a_a1_multi_dialogue':'A-MultiDlg','a2_tts_parallel':'A2-TTS'
}
targets = {'a_music':150,'phase_a_audio':200,'c_code':350,'a_augment':100}
for d,l in labels.items():
    sz = phases_data.get(d,0)
    gb = sz/1073741824
    tgt = targets.get(d,0)
    if tgt>0:
        pct=min(100,sz/(tgt*1073741824)*100)
        bar='█'*int(pct/5)+'░'*(20-int(pct/5))
        st='✅' if pct>=90 else ('🟡' if pct>=30 else '🔴')
        print(f"  {st} {l:12s}: {gb:>8.1f}GB /{tgt:>3d}GB [{bar}] {pct:.0f}%")
    else:
        print(f"  •  {l:12s}: {gb:>8.1f}GB")

# 6. Active downloading files (>5MB)
print("\n[Active Downloads >5MB]:")
out = r(f"""find {BASE} -type f \\( -name '*.tar.gz' -o -name '*.zip' -o -name '*.bz2' \\) -size +5M 2>/dev/null | while read f; do
sz=$(stat -c%s "$f"); fn=$(basename "$f"); pd=$(dirname "$f"|xargs basename); echo "${{sz}}|${{pd}}/${{fn}}"
done | sort -rn | head -20""", timeout=30)
if out:
    for line in out.split('\n'):
        if '|' in line:
            s,f=line.split('|',1)
            sb=int(s) if s.isdigit() else 0
            ss=f"{sb/1073741824:.2f}GB" if sb>1073741824 else f"{sb/1048576:.0f}MB"
            print(f"      {ss:>8}  {f}")
else:
    print("      (none)")

# 7. Disk & Network
disk = r("df -h NAS_VOLUME/ | tail -1")
print(f"\n[Disk] {disk}")
print(f"[Total Data] {total/1099511627776:.2f} TB ({total/1073741824:.0f} GB)")

s1 = r("cat /proc/net/dev | head -3 | tail -1")
time.sleep(3)
s2 = r("cat /proc/net/dev | head -3 | tail -1")
try:
    p1,p2=s1.split(),s2.split()
    sp=(int(p2[1])-int(p1[1]))//3
    if sp>1048576: print(f"[Speed] ⬇️ {sp/1048576:.1f} MB/s")
    elif sp>1024: print(f"[Speed] ⬇️ {sp/1024:.1f} KB/s")
    else: print(f"[Speed] ⬇️ {sp} B/s")
except: pass

ssh.close()
