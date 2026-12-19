import paramiko, time

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=60):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

out, err = run(r'''
echo "=== Speed: 3 samples of 15 sec each ==="
for i in 1 2 3; do
    R1=$(cat /proc/net/dev | grep eth0 | awk '{print $2}')
    sleep 15
    R2=$(cat /proc/net/dev | grep eth0 | awk '{print $2}')
    DIFF=$((R2-R1))
    if [ $DIFF -gt 1048576 ]; then
        echo "Sample $i: +$((DIFF/1048576)) MB/15s = $((DIFF/1048576*4)) MB/s"
    else
        echo "Sample $i: +$((DIFF/1024)) KB/15s (slow)"
    fi
done

echo ""
echo "=== Breakdown: which servers are fast/slow? ==="
echo "--- Connections per target server ---"
ss -tnp 2>/dev/null | grep aria2c | awk '{print $5}' | sed 's/:.*//' | sort | uniq -c | sort -rn | head -15

echo ""
echo "--- aria2c CPU usage (top 10) ---"
ps aux | grep aria2c | grep -v grep | sort -k3 -rn | head -10 | awk '{printf "PID=%s CPU=%s%% MEM=%s%% CMD=%.80s\n",$2,$3,$4,$11}'

echo ""
echo "--- Downloading files by source type ---"
echo "[OpenSLR] files:"
find NAS_VOLUME/科研素材/v42_infinite_dataset/raw -name "*.tar.gz" -o -name "*.tgz" 2>/dev/null | while IFS= read -r f; do
    sz=$(stat -c%s "$f" 2>/dev/null||echo 0)
    has_aria2=""
    [ -f "$f.aria2" ] && has_aria2=" [DOWN]"
    printf "%10d MB  %s%s\n" $((sz/1048576)) "$(basename "$f")" "$has_aria2"
done | sort -rn | head -10

echo ""
echo "[HF/HuggingFace] files:"
find NAS_VOLUME/科研素材/v42_infinite_dataset/raw -name "*.zip" -o -name "*.parquet" 2>/dev/null | while IFS= read -r f; do
    sz=$(stat -c%s "$f" 2>/dev/null||echo 0)
    has_aria2=""
    [ -f "$f.aria2" ] && has_aria2=" [DOWN]"
    printf "%10d MB  %s%s\n" $((sz/1048576)) "$(basename "$f")" "$has_aria2"
done | sort -rn | head -10

echo ""
echo "[Wikipedia] files:"
find NAS_VOLUME/科研素材/v42_infinite_dataset/raw -name "*.bz2" 2>/dev/null | while IFS= read -r f; do
    sz=$(stat -c%s "$f" 2>/dev/null||echo 0)
    has_aria2=""
    [ -f "$f.aria2" ] && has_aria2=" [DOWN]"
    printf "%10d MB  %s%s\n" $((sz/1048576)) "$(basename "$f")" "$has_aria2"
done | sort -rn | head -10

echo ""
echo "=== Stalled processes (CPU=0%) ==="
STALLED=$(ps aux | grep 'aria2c.*-d' | grep -v grep | awk '$3==0 {print $2}' | wc -l)
ACTIVE=$(ps aux | grep 'aria2c.*-d' | grep -v grep | awk '$3>0 {print $2}' | wc -l)
echo "Stalled (CPU=0): $STALLED"
echo "Active (CPU>0): $ACTIVE"

echo ""
echo "=== Disk write speed test ==="
dd if=/dev/zero of=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/.speedtest bs=1M count=100 2>/dev/null
rm -f NAS_VOLUME/科研素材/v42_infinite_dataset/raw/.speedtest
echo "(disk write OK if no error)"
''')
print(out)
client.close()
