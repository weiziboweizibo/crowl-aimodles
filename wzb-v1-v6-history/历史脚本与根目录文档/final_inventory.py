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

print("=" * 70)
print("FINAL COMPREHENSIVE INVENTORY", time.strftime('%Y-%m-%d %H:%M:%S'))
print("=" * 70)

# Get ALL directories and their sizes
print("\n[COMPLETE DIRECTORY TREE WITH SIZES]")
out = r(f"""for d in {BASE}/*/; do
    if [ -d "$d" ]; then
        sz=$(du -sb "$d" 2>/dev/null | cut -f1)
        nm=$(echo "$d" | sed 's|.*/raw/||' | sed 's|/$||')
        file_cnt=$(find "$d" -type f 2>/dev/null | wc -l)
        echo "${{sz}}|${{nm}}|${{file_cnt}}"
    fi
done | sort -rn""", timeout=60)

dirs_data = []
if out:
    for line in out.split('\n'):
        if '|' in line:
            parts = line.split('|')
            if len(parts) >= 3:
                try:
                    sz = int(parts[0])
                    nm = parts[1]
                    fc = int(parts[2])
                    dirs_data.append((sz, nm, fc))
                except:
                    pass

total_all = 0
for sz, nm, fc in sorted(dirs_data, key=lambda x: -x[0]):
    gb = sz / 1073741824
    total_all += sz
    if gb >= 1.0:
        print(f"  {gb:>10.1f} GB  ({fc:>5d} files)  {nm}")
    else:
        print(f"  {gb:>10.2f} GB  ({fc:>5d} files)  {nm}")

print(f"\n{'='*70}")
print(f"TOTAL: {total_all/1099511627776:.2f} TB ({total_all/1073741824:.0f} GB)")
print(f"Total directories: {len(dirs_data)}")

# Categorize into plan phases
print("\n" + "=" * 70)
print("PLAN COMPLIANCE CHECK")
print("=" * 70)

# Map actual dirs to plan categories
plan_map = {
    'B-Text': ['b_text', 'phase_b_text'],
    'D-Dialect': ['d_dialects'],
    'A-TTS/Audio': ['phase_a_audio', 'a2_tts_parallel', 'a_tts', 'a3_music_env'],
    'A-Dialogue': ['a_a1_zh_dialogue', 'a_a1_en_dialogue', 'a_a1_multi_dialogue', 'a_dialogue'],
    'A-Music': ['a_music'],
    'C-Code': ['c_code', 'phase_c_code'],
    'A-Augment': ['a_augment'],
}

targets_gb = {
    'B-Text': 600, 'D-Dialect': 150, 'A-TTS/Audio': 200,
    'A-Dialogue': 388, 'A-Music': 150, 'C-Code': 350, 'A-Augment': 100,
}

for cat_name, dir_list in plan_map.items():
    cat_total = 0
    dir_details = []
    for d in dir_list:
        for sz, nm, fc in dirs_data:
            if nm == d or nm.startswith(d.replace('*','')):
                cat_total += sz
                gb = sz / 1073741824
                dir_details.append(f"    {nm}: {gb:.1f}GB")
                break
    
    target = targets_gb.get(cat_name, 9999)
    pct = min(100, cat_total / (target * 1073741024) * 100) if target < 9999 else 100
    
    bar_len = min(25, int(pct/4))
    bar = '█' * bar_len + '░' * (25 - bar_len)
    
    status = '✅✅' if pct >= 100 else ('✅' if pct >= 80 else ('🟡' if pct >= 40 else '🔴'))
    
    print(f"\n{status} {cat_name:15s}: {cat_total/1073741824:>8.1f}GB / {target:>3d}GB [{bar}] {pct:.0f}%")
    for dd in dir_details:
        print(dd)

disk = r("df -h NAS_VOLUME/ | tail -1")
print(f"\n💾 {disk}")

# Large files summary (>1GB)
print("\n" + "=" * 70)
print("LARGEST FILES (>1GB)")
print("=" * 70)

big_out = r(f"""find {BASE} -type f -size +1G 2>/dev/null | while read f; do
sz=$(stat -c%s "$f"); fn=$(basename "$f"); pd=$(dirname "$f"|sed 's|.*/raw/||'); echo "${{sz}}|${{pd}}/${{fn}}"
done | sort -rn""", timeout=30)

big_count = 0
big_total = 0
if big_out:
    for line in big_out.split('\n'):
        if '|' in line:
            s,f=line.split('|',1)
            sb=int(s) if s.isdigit() else 0
            big_count += 1
            big_total += sb
            ss=f"{sb/1073741824:.1f}GB"
            print(f"  {ss:>7}  {f}")

print(f"\n  {big_count} files >1GB, totaling {big_total/1073741824:.0f}GB")

# Monitor & process status
wg = r("ps aux | grep wget | grep -v grep | wc -l")
py = r("ps aux | grep python3 | grep -v grep | wc -l")
mon = r("ps aux | grep auto_monitor_v2 | grep -v grep | wc -l")
print(f"\n📊 Processes: Wget={wg}, Python={py}, Monitor={'YES' if int(mon)>0 else 'NO'}")

# Network speed
s1 = r("cat /proc/net/dev | head -3 | tail -1")
time.sleep(3)
s2 = r("cat /proc/net/dev | head -3 | tail -1")
try:
    p1,p2=s1.split(),s2.split()
    sp=(int(p2[1])-int(p1[1]))//3
    if sp>1048576: print(f"🌐 ⬇️ {sp/1048576:.1f} MB/s")
    elif sp>1024: print(f"🌐 ⬇️ {sp/1024:.1f} KB/s")
except: pass

ssh.close()

print("\n" + "=" * 70)
print("CONCLUSION:")
print("=" * 70)
