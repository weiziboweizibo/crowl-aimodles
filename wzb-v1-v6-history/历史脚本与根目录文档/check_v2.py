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
MONLOG = "NAS_VOLUME/科研素材/v42_infinite_dataset/monitor.log"

print("=" * 65)
print("STATUS AFTER 3MIN -", time.strftime('%H:%M:%S'))
print("=" * 65)

# Monitor alive?
pid = r("ps aux | grep auto_monitor_v2 | grep -v grep | wc -l")
print(f"\n[Monitor] {'ALIVE' if int(pid)>0 else 'DEAD'}")

# Wget processes
wg = r("ps aux | grep wget | grep -v grep | wc -l")
print(f"[Wget] {wg} processes")

if int(wg) > 0:
    wg_detail = r("ps aux | grep wget | grep -v grep")
    print("   Details:")
    for line in wg_detail.split('\n')[:10]:
        if line.strip():
            parts = line.split()
            url = ' '.join(parts[15:]) if len(parts) > 15 else ''
            if len(url) > 45: url = url[:45] + "..."
            print(f"      PID={parts[1]} {url}")

# Latest monitor log (last cycle)
log_tail = r(f"tail -50 {MONLOG}", timeout=15)
if log_tail:
    seen = set()
    print("\n[Monitor Log (deduped)]:")
    for line in log_tail.split('\n'):
        s = line.strip()
        if s and s not in seen:
            seen.add(s)
            # Skip duplicate lines (monitor writes twice due to stdout+log)
            print(f"   {s}")

# Check new download files in wget_ directories
print("\n[New Download Files in wget_* dirs]:")
out = r(f"""find {BASE}/a_music/wget_* {BASE}/c_code/wget_* {BASE}/a_augment/wget_* -type f \\( -name '*.tar.gz' -o -name '*.zip' -o -name '*.bz2' \\) 2>/dev/null | while read f; do
sz=$(stat -c%s "$f"); fn=$(basename "$f"); pd=$(dirname "$f"|xargs basename); echo "${{sz}}|${{pd}}/${{fn}}"
done | sort -rn""", timeout=20)
if out and out.strip():
    total_new = 0
    for line in out.split('\n'):
        if '|' in line:
            s,f=line.split('|',1)
            sb=int(s) if s.isdigit() else 0
            total_new += sb
            ss=f"{sb/1048576:.0f}MB" if sb<1048576 else f"{sb/1073741824:.1f}GB"
            print(f"   {ss:>8}  {f}")
    print(f"   Total new: {total_new/1048576:.0f}MB")
else:
    print("   (no files yet)")

# Wget error logs
print("\n[Wget Error Samples]:")
for name in ["maestro_audio","nsynth_audio","fma_medium","csn_python","demand_noise"]:
    lpath = f"NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/wg_{name}.log"
    tail = r(f"tail -3 '{lpath}' 2>/dev/null", timeout=5)
    if tail:
        err = "ERR" if "ERROR" in tail or "404" in tail or "failed" in tail.lower() else "OK"
        sz_info = ""
        if "saved" in tail.lower() or "200 OK" in tail:
            sz_info = " [downloaded!]"
        print(f"   [{name}] {err}{sz_info}: {tail[:80]}")

# Disk
disk = r("df -h NAS_VOLUME/ | tail -1")
print(f"\n[Disk] {disk}")

# Speed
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
