import paramiko, time

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=60):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

RAW = 'NAS_VOLUME/科研素材/v42_infinite_dataset/raw'

out, err = run(r'''
echo "=== DIAGNOSIS: Where does the data go? ==="

echo ""
echo "--- Test 1: Watch SINGLE file growth (magicdata_train, biggest active download) ---"
F="NAS_VOLUME/科研素材/v42_infinite_dataset/raw/a_a1_zh_dialogue/magicdata_train.tar.gz"
if [ -f "$F" ]; then
    echo "Has .aria2 control: $([ -f "$F.aria2" ] && echo YES || echo NO)"
    S1=$(stat -c%s "$F")
    MOD1=$(stat -c%Y "$F")
    echo "Size now: $((S1/1048576)) MB, last_mod: $(date -d @$MOD1 '+%H:%M:%S')"
    
    # Sample 5 times, every 10 sec
    for i in 1 2 3 4 5; do
        sleep 10
        S2=$(stat -c%s "$F")
        D=$((S2-S1))
        if [ $D -gt 0 ]; then
            echo "  +${i}: $((S2/1048576)) MB (growth: $((D/1024)) KB in 10s = $((D/1024/10)) KB/s)"
        else
            echo "  +${i}: $((S2/1048576)) MB (NO growth)"
        fi
        S1=$S2
    done
else
    echo "File not found!"
fi

echo ""
echo "--- Test 2: Check aria2c HIDDEN temp files ---"
# aria2c may write to hidden segments before final file
echo "aria2c temp segments:"
find NAS_VOLUME/科研素材/v42_infinite_dataset/raw -name "*.aria2" -size +1048576 2>/dev/null | while read f; do
    sz=$(stat -c%s "$f")
    target=$(echo "$f" | sed 's/.aria2//')
    printf "%10d bytes  %s -> %s\n" $sz "$(basename "$f")" "$(basename "$target")"
done | sort -rn | head -10

echo ""
echo "--- Test 3: aria2c error log (recent errors?) ---"
tail -20 NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/aria2_v9.log 2>/dev/null || echo "(no v9 log)"

echo ""
echo "--- Test 4: Are processes REALLY working? Check CPU over 15 sec ---"
PID=$(ps aux | grep 'aria2c.*magicdata' | grep -v grep | awk '{{print $2}}' | head -1)
if [ -n "$PID" ]; then
    echo "Watching PID=$PID (magicdata download)"
    for i in 1 2 3; do
        CPU=$(ps -p $PID -o %cpu --no-headers 2>/dev/null | tr -d ' ')
        MEM=$(ps -p $PID -o %mem --no-headers 2>/dev/null | tr -d ' ')
        STATE=$(ps -p $PID -o state --no-headers 2>/dev/null | tr -d ' ')
        echo "  sample $i: CPU=${CPU}% MEM=${MEM}% STATE=${STATE}"
        sleep 5
    done
else
    echo "No magicdata process found!"
fi

echo ""
echo "--- Test 5: Network RX vs Disk WRITE comparison ---"
NET_R1=$(cat /proc/net/dev | grep eth0 | awk '{print $2}')
DISK_W1=$(grep sda2 /proc/diskstats | awk '{print $10}')  # sector writes
sleep 15
NET_R2=$(cat /proc/net/dev | grep eth0 | awk '{print $2}')
DISK_W2=$(grep sda2 /proc/diskstats | awk '{print $10}')
NET_DIFF=$((NET_R2-NET_R1))
DISK_DIFF=$(( (DISK_W2-DISK_W1)*512 ))
echo "Network RX: +$((NET_DIFF/1048576)) MB in 15s"
echo "Disk WRITE: +$((DISK_DIFF/1048576)) MB in 15s"
if [ $DISK_DIFF -gt 0 ] && [ $NET_DIFF -gt 0 ]; then
    RATIO=$((DISK_DIFF*100/NET_DIFF))
    echo "Write/RX ratio: ${RATIO}% (should be <100%, low ratio = buffering)"
fi

echo ""
echo "--- Test 6: HDD write speed benchmark ---"
dd if=/dev/zero of=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/.hdd_speedtest bs=64M count=16 oflag=direct 2>&1 | tail -1
rm -f NAS_VOLUME/科研素材/v42_infinite_dataset/raw/.hdd_speedtest
echo "(above = raw HDD sequential write speed)"
''')
print(out)
client.close()
