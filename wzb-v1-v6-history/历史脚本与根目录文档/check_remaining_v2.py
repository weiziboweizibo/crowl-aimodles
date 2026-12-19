import paramiko
import time

NAS = "REDACTED_NAS_HOST"
USER = "REDACTED_USER"
PASS = "REDACTED_PASSWORD"
BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(NAS, username=USER, password=PASS, timeout=15)

def r(cmd, t=15):
    i, o, e = ssh.exec_command(cmd, timeout=t)
    return o.read().decode('utf-8', errors='replace').strip()

print("=" * 70)
print(f"📋 还有哪些没下完? — {time.strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 70)

# ====== Part 1: 正在下载的 (真实进程) ======
print("\n【A】🔄 当前正在下载(6个活跃进程):")
active = r("ps aux | grep 'dl_' | grep python3 | grep -v grep")
if active:
    for line in active.split('\n'):
        parts = line.split()
        if len(parts) >= 11:
            name = parts[11].split('/')[-1].replace('dl_','').replace('.py','')
            print(f"   🔄 {name}")

# ====== Part 2: 各Phase目录 — 哪些有数据、哪些空的 ======
print("\n【B】📁 各Phase子目录实际数据情况:\n")

for phase, path, label in [
    ("a_music", f"{BASE}/a_music", "A3-音乐"),
    ("b_text", f"{BASE}/b_text", "B-文本"),
    ("c_code", f"{BASE}/c_code", "C-代码"),
    ("d_dialects", f"{BASE}/d_dialects", "D-方言"),
]:
    # 列出所有子目录名
    subdirs = r(f"ls -d {path}/*/ 2>/dev/null | xargs -I{{}} basename {{}}")
    
    has_data = []
    empty_or_small = []
    
    if subdirs:
        for sd in subdirs.split('\n'):
            if not sd.strip():
                continue
            full = f"{path}/{sd}"
            sz_b = r(f"du -sb '{full}' 2>/dev/null | cut -f1")
            try:
                sz_int = int(sz_b) if sz_b else 0
            except:
                sz_int = 0
            
            if sz_int > 104857600:  # >100MB
                gb = sz_int / 1073741824
                has_data.append((sd, gb))
            elif sz_int < 1048576:  # <1MB
                empty_or_small.append(sd)
        
        print(f"\n  ▶ {label} ({path.split('/')[-1]}): {len(has_data)}有数据 / {len(empty_or_small)}空或极小")
        
        if has_data:
            print(f"     有数据的:")
            for sd, gb in sorted(has_data, key=lambda x: -x[1])[:10]:
                print(f"       ✅ {sd:35s} {gb:.1f} GB")
        
        if empty_or_small:
            print(f"     空或极小的({len(empty_or_small)}个):")
            for sd in empty_or_small[:30]:
                print(f"       ⬚ {sd}")
            if len(empty_or_small) > 30:
                print(f"       ... 还有{len(empty_or_small)-30}个")

# ====== Part 3: 磁盘 ======
disk = r("df -h NAS_VOLUME/ | tail -1")
print(f"\n💾 磁盘: {disk}")

# ====== Part 4: b_text TOP大目录详细 ======
print("\n【C】📖 b_text 大数据集详情 (>500MB):")
b_big = r("for d in NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/*/; do sz=$(du -sb '$d' 2>/dev/null | cut -f1); if [ \"$sz\" -gt 524288000 ]; then echo \"$sz $(basename $d)\"; fi; done | sort -rn")
if b_big:
    total_gb = 0
    for line in b_big.split('\n'):
        parts = line.split(' ', 1)
        if len(parts) == 2:
            sz_b = int(parts[0])
            name = parts[1]
            gb = sz_b / 1073741824
            total_gb += gb
            print(f"   {gb:>8.1f} GB  {name}")
    print(f"   {'':>9s}{'─'*40}")
    print(f"   {total_gb:>8.1f} GB  合计")

ssh.close()

print("\n" + "=" * 70)
print("💡 说明:")
print("  🔄 = 正在下载中")
print("  ✅ = 已有数据(>100MB)")
print("  ⬚ = 空/极小(<1MB) → 需要下载或已失败")
print("=" * 70)
