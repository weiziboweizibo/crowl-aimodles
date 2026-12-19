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

BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset"

print("=" * 65)
print("DEEP SCAN -", time.strftime('%H:%M:%S'))
print("=" * 65)

# 1. Broad search for ALL large files in entire v42 dir
print("\n[1] 全目录大文件扫描(>100MB):")
out = r(f"""find {BASE} -type f -size +100M 2>/dev/null | while read f; do
sz=$(stat -c%s "$f"); fn=$(basename "$f")
pd=$(dirname "$f"|sed 's|.*/v42_infinite_dataset/||')
echo "${{sz}}|${{pd}}/${{fn}}"
done | sort -rn | head -25""", timeout=30)

if out:
    total_sz = 0
    for line in out.split('\n'):
        if '|' in line:
            s,f = line.split('|',1)
            sb = int(s) if s.isdigit() else 0
            total_sz += sb
            ss = f"{sb/1073741824:.2f}GB" if sb>1073741824 else f"{sb/1048576:.0f}MB"
            print(f"  {ss:>8}  {f}")
    print(f"\n  大文件总计: {total_sz/1073741824:.1f} GB")

# 2. Check subdirectories structure (find hidden data)
print("\n[2] 目录结构(一级+二级大小):")
out = r(f"""for d in {BASE}/raw/*/ {BASE}/*/; do
    if [ -d "$d" ]; then
        sz=$(du -sb "$d" 2>/dev/null | cut -f1)
        nm=$(echo "$d" | sed 's|.*/v42_infinite_dataset/||' | sed 's|/$||')
        echo "${{sz}}|${{nm}}"
    fi
done | sort -rn""", timeout=30)

if out:
    for line in out.split('\n'):
        if '|' in line:
            s,n = line.split('|',1)
            try:
                gb = int(s)/1073741824
                print(f"  {gb:>8.1f}GB  {n}")
            except: pass

# 3. Check the specific previously-seen files
print("\n[3] 检查之前的大文件:")
prev_files = [
    "a_a1_zh_dialogue/magicdata_train.tar.gz",
    "phase_a_audio/libritts_to500.tar.gz",
    "a2_tts_parallel/lt_train-other-500.tar.gz",
    "phase_a_audio/libritts_clean360.tar.gz",
    "a_a1_zh_dialogue/aishell4_train_M.tar.gz",
    "b_text/wiki_en.xml.bz2",
]
for pf in prev_files:
    full = f"{BASE}/{pf}"
    sz = r(f"stat -c%s '{full}' 2>/dev/null", timeout=5)
    if sz and sz.isdigit():
        sb = int(sz)
        ss = f"{sb/1073741824:.1f}GB" if sb>1073741824 else f"{sb/1048576:.0f}MB"
        print(f"  {ss:>8}  {pf}")

# 4. Process details
print("\n[4] 进程详情:")
procs = r("ps aux | grep -E '(python3|wget)' | grep -v grep", timeout=10)
if procs:
    for line in procs.split('\n'):
        if line.strip():
            parts = line.split()
            cmd = ' '.join(parts[11:])
            if len(cmd)>80: cmd = cmd[:80]+'...'
            print(f"  PID={parts[1]} {cmd}")
else:
    print("  无下载进程运行!")

# 5. Recent log activity
print("\n[5] 最近日志:")
logs = r("ls -lt /tmp/wget_verified.log /tmp/wget_all.log /tmp/hf_download/*.log 2>/dev/null | head -8", timeout=10)
if logs:
    for line in logs.split('\n'):
        if line.strip():
            lf = line.split()[-1]
            tail = r(f"tail -1 '{lf}' 2>/dev/null", timeout=5)
            fn = lf.split('/')[-1].replace('.log','')
            print(f"  [{fn}] {tail[:100]}")

# Disk & speed
disk = r("df -h NAS_VOLUME/ | tail -1")
print(f"\n[磁盘] {disk}")

s1 = r("cat /proc/net/dev | head -3 | tail -1")
time.sleep(3)
s2 = r("cat /proc/net/dev | head -3 | tail -1")
try:
    p1,p2=s1.split(),s2.split()
    sp=(int(p2[1])-int(p1[1]))//3
    if sp>1024: print(f"[网速] ⬇️ {sp/1024:.1f} KB/s")
except: pass

ssh.close()
