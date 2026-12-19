import paramiko
import base64

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

def run(cmd, t=120):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

fix = r'''
SD=$(find NAS_VOLUME -name "00_setup_nas.sh" -type f 2>/dev/null | head -1 | xargs dirname 2>/dev/null)
DD=$(dirname "$SD")
RAW="$DD/raw"
LOGS="$DD/logs"
ARIA2='NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c'
LIBDIR='NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib'
export LD_LIBRARY_PATH="$LIBDIR"

LIST_B="$D/../download_list_b.txt"
LIST_C="$D/../download_list_c.txt"
LIST_D="$D/../download_list_d.txt"

echo "=== FIX: Restart Phase-B/C/D with LD_LIBRARY_PATH ==="

COMMON_OPTS="--check-certificate=false \
    --max-tries=5 --retry-wait=3 \
    --timeout=120 --connect-timeout=30 \
    --max-concurrent-downloads=10 \
    --split=16 --min-split-size=1M \
    --max-connection-per-server=16 \
    --continue=true --allow-overwrite=true \
    --auto-file-renaming=false \
    --summary-interval=10 \
    --log-level=warn --console-log-level=warn"

# Check if Phase-A is still running
echo ""
echo "[CHECK] Phase-A aria2c:"
ps aux | grep "aria2c.*PhaseA\|aria2c.*list_a" | grep -v grep || echo "Phase-A dead, restarting..."

# If Phase-A list exists and no aria2c is using it, restart A too
if ! ps aux | grep -q "aria2c.*list_a\|aria2c.*phase_a" | grep -v grep; then
    echo "[RESTART] Phase-A..."
    nohup env LD_LIBRARY_PATH="$LIBDIR" $ARIA2 $COMMON_OPTS \
        -i "$D/../download_list_a.txt" \
        --log="$L/aria2_phaseA.log" \
        > "$L/aria2A_output.log" 2>&1 &
    echo "Phase-A restarted PID: $!"
fi

# Launch Phase-B
echo ""
echo "[LAUNCH] Phase-B Wikipedia..."
nohup env LD_LIBRARY_PATH="$LIBDIR" $ARIA2 $COMMON_OPTS \
    -i "$LIST_B" \
    --log="$L/aria2_phaseB.log" \
    > "$L/aria2B_output.log" 2>&1 &
PID_B=$!
echo "Phase-B PID: $PID_B"

# Launch Phase-C
echo "[LAUNCH] Phase-C Code..."
nohup env LD_LIBRARY_PATH="$LIBDIR" $ARIA2 $COMMON_OPTS \
    -i "$LIST_C" \
    --log="$L/aria2_phaseC.log" \
    > "$L/aria2C_output.log" 2>&1 &
PID_C=$!
echo "Phase-C PID: $PID_C"

# Launch Phase-D
echo "[LAUNCH] Phase-D Dialects..."
nohup env LD_LIBRARY_PATH="$LIBDIR" $ARIA2 $COMMON_OPTS \
    -i "$LIST_D" \
    --log="$L/aria2_phaseD.log" \
    > "$L/aria2D_output.log" 2>&1 &
PID_D=$!
echo "Phase-D PID: $PID_D"

sleep 20

echo ""
echo "========== RESULTS =========="
echo "All aria2c processes:"
ps aux | grep aria2c | grep -v grep | grep -v "7748"
echo ""

TOTAL=0
for f in $(find "$RAW" -type f 2>/dev/null); do
    sz=$(stat -c%s "$f" 2>/dev/null || echo 0)
    TOTAL=$((TOTAL + sz))
done
echo "Total downloaded: $(( TOTAL/1048576 )) MB ($(( TOTAL/1073741824 )) GB)"

echo ""
echo "--- Dir sizes ---"
du -sh "$RAW"/phase_* 2>/dev/null

echo ""
echo "--- Files >100MB (growing) ---"
find "$RAW" -type f -size +104857600 -mmin -5 2>/dev/null | while IFS= read -r f; do
    sz=$(stat -c%s "$f")
    printf "%10d MB  %s\n" $((sz/1048576)) "$(echo $f | sed "s|$RAW/||")"
done | sort -rn | head -20 || echo "(checking...)"

echo ""
df -h NAS_VOLUME | tail -1
'''

b64 = base64.b64encode(fix.encode('utf-8')).decode('ascii')
out, err = run(f'echo "{b64}" | base64 -d | bash 2>/dev/null', 120)
print(out)

client.close()