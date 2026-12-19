import paramiko, time

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=120):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

R = 'NAS_VOLUME/科研素材/v42_infinite_dataset/raw'
LOGS = 'NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs'

# Wait 60 seconds for processes to start
time.sleep(5)

cmd = r'''
echo "========== V15 FIX VERIFICATION =========="

echo ""
echo "=== 1. Active Processes ==="
echo "curl Wiki (sequential): $(ps aux | grep 'curl.*wiki' | grep -v grep | wc -l)"
echo "hf download:           $(ps aux | grep 'hf download' | grep -v grep | wc -l)"
echo ""
ps aux | grep 'hf download' | grep -v grep | awk '{printf "  PID=%s CPU=%s%% MEM=%s%% CMD=%.70s\n",$2,$3,$4,$11" "$12" "$13}'

echo ""
echo "=== 2. Wikipedia Status ==="
echo "Files >1MB:"
ls -lhS ''' + R + '''/b_text/wiki_*.bz2 2>/dev/null | head -10
echo ""
echo "Files <1KB (error files remaining?):"
find ''' + R + '''/b_text -name "wiki_*.bz2" -size -1024 2>/dev/null | wc -l
echo "small files"

echo ""
echo "=== 3. Fixed Datasets (NEW correct IDs) ==="
for pair in \
    "esc50:a3_music_env/esc50" \
    "hifi_tts_new:a2_tts_parallel/hifi_tts_new" \
    "codealpaca_fix:c_code/codealpaca_fix" \
    "refinecode_fix:c_code/refinecode_fix" \
    "cantonese_asr_fix:d_dialects/cantonese_asr_fix" \
    "hplt_3.0:b_text/hplt_3.0"; do
    name="${pair%%:*}"
    path="''' + R + '''/${pair##*:}"
    if [ -d "$path" ]; then
        sz=$(du -sh "$path" 2>/dev/null | awk '{print $1}')
        fc=$(find "$path" -type f 2>/dev/null | wc -l)
        printf "  %-20s %s (%d files)\n" "$name:" "$sz" "$fc"
    else
        printf "  %-20s NOT CREATED YET\n" "$name:"
    fi
done

echo ""
echo "=== 4. Previously Working Downloads (should still be alive) ==="
for pair in \
    "C4:b_text/c4" \
    "FLEURS:d_dialects/fleurs" \
    "TheStack:c_code/the_stack_v1"; do
    name="${pair%%:*}"
    path="''' + R + '''/${pair##*:}"
    if [ -d "$path" ]; then
        sz=$(du -sh "$path" 2>/dev/null | awk '{print $1}')
        fc=$(find "$path" -type f 2>/dev/null | wc -l)
        growing=""
        [ -d "$path" ] && find "$path" -type f -mmin -2 2>/dev/null | head -1 >/dev/null && growing=" [GROWING]"
        printf "  %-12s %s (%d files)%s\n" "$name:" "$sz" "$fc" "$growing"
    fi
done

echo ""
echo "=== 5. Speed Test (30s) ==="
T1=$(date +%s)
TOTAL1=0
for f in $(find ''' + R + ''' -type f 2>/dev/null); do
    sz=$(stat -c%s "$f" 2>/dev/null || echo 0)
    TOTAL1=$((TOTAL1+sz))
done
echo "  T0: $((TOTAL1/1073741824)) GB"
sleep 30
T2=$(date +%s)
TOTAL2=0
for f in $(find ''' + R + ''' -type f 2>/dev/null); do
    sz=$(stat -c%s "$f" 2>/dev/null || echo 0)
    TOTAL2=$((TOTAL2+sz))
done
DIFF=$((TOTAL2-TOTAL1))
ELAPSED=$((T2-T1))
if [ $DIFF -gt 1048576 ]; then
    BPS=$((DIFF/ELAPSED))
    MBPS=$((BPS/1048576))
    echo "  T1: $((TOTAL2/1073741824)) GB"
    echo "  SPEED: ~${MBPS} MB/s"
else
    echo "  T1: $((TOTAL2/1073741824)) GB"
    echo "  SPEED: 0 MB/s (Wiki sequential may be slow)"
fi

echo ""
echo "=== 6. Error Log Check ==="
grep -i "error\|fail\|not found\|denied" ''' + LOGS + '''/aria2_v15_hf.log 2>/dev/null | tail -8 || echo "(clean so far)"

df -h NAS_VOLUME | tail -1
echo "DONE"
'''

out, err = run(cmd)
print(out)
client.close()
