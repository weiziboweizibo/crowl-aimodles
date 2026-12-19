import paramiko, time

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=90):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

RAW = 'NAS_VOLUME/科研素材/v42_infinite_dataset/raw'

out, err = run(f'''
echo "=== CORRECT speed: measure FILE SIZE growth (disk write) ==="
echo "Method: sum all file sizes in raw/, wait 30s, diff = real disk throughput"

T1=$(date +%s)
# Measure total bytes on disk (actual written data)
TOTAL1=0; FC1=0
for f in $(find {RAW} -type f 2>/dev/null); do
    sz=$(stat -c%s "$f" 2>/dev/null || echo 0)
    TOTAL1=$((TOTAL1+sz))
    FC1=$((FC1+1))
done
echo "T0 ($T1): $((TOTAL1/1073741824)) GB in $FC1 files"

sleep 30

T2=$(date +%s)
TOTAL2=0; FC2=0
for f in $(find {RAW} -type f 2>/dev/null); do
    sz=$(stat -c%s "$f" 2>/dev/null || echo 0)
    TOTAL2=$((TOTAL2+sz))
    FC2=$((FC2+1))
done
DIFF=$((TOTAL2-TOTAL1))
ELAPSED=$((T2-T1))

if [ $ELAPSED -gt 0 ] && [ $DIFF -gt 0 ]; then
    BPS=$((DIFF/ELAPSED))
    MBPS=$((BPS/1048576))
    echo "T1 ($T2): $((TOTAL2/1073741824)) GB in $FC2 files"
    echo ""
    echo "========== REAL DISK WRITE SPEED =========="
    echo "Growth:     +$((DIFF/1048576)) MB in ELAPSED_VALs"
    echo "Throughput: ~MBPS_VAL MB/s (GBPS_VAL GB/s)"
    echo ""
    if [ $MBPS -lt 50 ]; then
        echo "STATUS: SLOW (< 50 MB/s) - HDD bottleneck or server limiting"
    elif [ $MBPS -lt 120 ]; then
        echo "STATUS: NORMAL for HDD (50-120 MB/s)"
    else
        echo "STATUS: FAST (> 120 MB/s) - good!"
    fi
else
    echo "No growth in ELAPSED2_VALs"
fi

echo ""
echo "=== Disk info (confirm HDD) ==="
cat /proc/mounts | grep volume1
lsblk -o NAME,SIZE,ROTA,TYPE,MOUNTPOINT 2>/dev/null | grep -E "volume|sd|md" | head -5
# ROTA=1 means HDD, ROTA=0 means SSD

echo ""
echo "=== I/O stats (iostat style) ==="
# Read disk I/O from /proc/diskstats
grep -E " sd[a-z]|md[0-]|nvme" /proc/diskstats 2>/dev/null | while read line; do
    DEV=$(echo "$line" | awk '{{print $3}}')
    READ_SECT=$(echo "$line" | awk '{{print $6}}')
    WRIT_SECT=$(echo "$line" | awk '{{print $10}}')
    echo "$DEV: read=$(((READ_SECT*512)/1048576))MB write=$(((WRIT_SECT*512)/1048576))MB"
done | head -5

echo ""
echo "=== Top growing files (real disk activity) ==="
find {RAW} -type f -mmin -1 -size +1048576 2>/dev/null | while IFS= read -r f; do
    sz=$(stat -c%s "$f")
    printf "%10d MB  %s\n" $((sz/1048576)) "$(echo $f|sed 's|{RAW}/||')"
done | sort -rn | head -15

echo ""
echo "=== aria2c processes with network connections ==="
ss -tnp 2>/dev/null | grep aria2c | wc -l
echo "active connections to servers"
''')
print(out)
client.close()
