import paramiko

NAS_IP = "REDACTED_NAS_HOST"
NAS_USER = "REDACTED_USER"
NAS_PASS = "REDACTED_PASSWORD"
FLEURS = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs/"

def ssh(cmd, t=60):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(NAS_IP, username=NAS_USER, password=NAS_PASS, timeout=t)
    i, o, e = c.exec_command(cmd, timeout=t)
    out = o.read().decode('utf-8', errors='replace')
    err = e.read().decode('utf-8', errors='replace')
    c.close()
    return out, err

print("=" * 70)
print("  修复错位文件 + 大文件扫描")
print("=" * 70)

# Step 1: 移动197个URL编码文件
print("\n[1] 移动 /REDACTED_HOMEDATA_ROOT%2F* 文件到FLEURS目录...")
move_script = '''#!/bin/bash
MOVED=0
FAIL=0
for f in /REDACTED_HOMEDATA_ROOT%2F*; do
    [ -f "$f" ] || continue
    bn=$(basename "$f")
    decoded=$(python3 -c "import urllib.parse; print(urllib.parse.unquote('$bn'))" 2>/dev/null)
    if [ -z "$decoded" ]; then
        decoded="$bn"
    fi
    target="''' + FLEURS + '''$decoded"
    tdir=$(dirname "$target")
    mkdir -p "$tdir"
    if cp "$f" "$target" 2>/dev/null; then
        MOVED=$((MOVED+1))
        rm -f "$f"
    else
        FAIL=$((FAIL+1))
    fi
done
echo "OK=$MOVED FAIL=$FAIL"
'''
out, err = ssh(move_script, t=180)
print(out.strip())
if 'err' in dir() and err.strip():
    print("ERR:", err[:300])

# Step 2: 检查残留
print("\n[2] 检查残留:")
out, _ = ssh("ls /REDACTED_HOMEDATA_ROOT%2F* 2>/dev/null | wc -l")
print(f"  剩余: {out.strip()} 个")

# Step 3: train.tar.gz 扫描 (关键!)
print("\n[3] train.tar.gz 完整性扫描:")
tar_check = '''
OK=0; MISS=0; SMALL=0; MLIST=""
for d in ''' + FLEURS + '''data/*/; do
    [ -d "$d" ] || continue
    l=$(basename "$d")
    t="${d}train.tar.gz"
    if [ -f "$t" ]; then
        s=$(stat -c%s "$t" 2>/dev/null || echo 0)
        if [ "$s" -gt 1048576 ]; then OK=$((OK+1))
        else SMALL=$((SMALL+1)); echo "TINY: $l ${s}B"; fi
    else MISS=$((MISS+1)); MLIST="${MLIST} $l"; fi
done
echo "STATS: ok=$OK small=$SMALL miss=$MISS"
echo "MISSING_LANGS:$MLIST"
'''
out, _ = ssh(tar_check, t=120)
print(out)

# Step 4: parquet状态
print("\n[4] Parquet文件:")
out, _ = ssh("find " + FLEURS + " -name '*.parquet' | wc -l")
print(f"  数量: {out.strip()}")

# Step 5: incomplete文件
print("\n[5] .incomplete文件:")
out, _ = ssh("find " + FLEURS + " -name '*.incomplete' | wc -l")
print(f"  数量: {out.strip()}")

# Step 6: 总大小变化
print("\n[6] FLEURS总大小:")
out, _ = ssh("du -sh " + FLEURS)
print(f"  {out.strip()}")

# Step 7: 磁盘空间
print("\n[7] 磁盘:")
out, _ = ssh("df -h NAS_VOLUME/ | tail -1")
print(f"  {out.strip()}")

# Step 8: 测试下载速度
print("\n[8] hf-mirror速度测试:")
out, _ = ssh("curl -o /dev/null -w '%{speed_download}' --connect-timeout 10 -m 15 'https://hf-mirror.com/google/fleurs/resolve/mainDATA_ROOT/af_za/train.tsv' 2>/dev/null && echo ' bytes/s'", t=25)
speed = out.strip()
try:
    spd_b = float(speed.split()[0]) if speed else 0
    if spd_b > 1048576:
        print(f"  速度: {spd_b/1048576:.1f} MB/s ✅")
    elif spd_b > 1024:
        print(f"  速度: {spd_b/1024:.1f} KB/s ⚠️")
    else:
        print(f"  速度: {spd_b:.0f} B/s ❌ 太慢!")
except:
    print(f"  原始: {speed}")

print("\n" + "=" * 70)
