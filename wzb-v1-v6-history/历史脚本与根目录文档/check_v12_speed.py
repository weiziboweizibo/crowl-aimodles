import paramiko, time

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=90):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

R = 'NAS_VOLUME/科研素材/v42_infinite_dataset/raw'

cmd = f'''
echo "=== REAL disk growth (30s sample) ==="
T1=$(date +%s)
TOTAL1=0
for f in $(find {R} -type f 2>/dev/null); do
    sz=$(stat -c%s "$f" 2>/dev/null || echo 0)
    TOTAL1=$((TOTAL1+sz))
done
echo "START: $((TOTAL1/1073741824)) GB"
sleep 30
T2=$(date +%s)
TOTAL2=0
for f in $(find {R} -type f 2>/dev/null); do
    sz=$(stat -c%s "$f" 2>/dev/null || echo 0)
    TOTAL2=$((TOTAL2+sz))
done
DIFF=$((TOTAL2-TOTAL1))
ELAPSED=$((T2-T1))
if [ $DIFF -gt 1048576 ]; then
    BPS=$((DIFF/ELAPSED))
    MBPS=$((BPS/1048576))
    echo "END:   $((TOTAL2/1073741824)) GB"
    echo "GROWTH: +$((DIFF/1048576)) MB in ELAPSED_VALs"
    echo "SPEED:  ~MBPS_VAL MB/s (REAL disk write)"
else
    echo "No growth in ELAPSED2_VALs"
fi

echo ""
echo "=== Active procs ==="
echo "curl: $(ps aux | grep curl | grep wiki | grep -v grep | wc -l)"
echo "hf:   $(ps aux | grep 'hf download' | grep -v grep | wc -l)"

echo ""
echo "=== The Stack v2 ==="
du -sh {R}/c_code/the_stack_v2/ 2>/dev/null
find {R}/c_code/the_stack_v2 -type f 2>/dev/null | wc -l
echo "files"

echo ""
echo "=== HPLT 3.0 ==="
du -sh {R}/b_text/hplt_3.0/ 2>/dev/null
find {R}/b_text/hplt_3.0 -type f 2>/dev/null | wc -l
echo "files"

echo ""
echo "=== Wikipedia files ==="
ls -lhS {R}/b_text/wiki_*.bz2 2>/dev/null | head -8

echo ""
echo "=== Phase totals ==="
du -sh {R}/a_* {R}/b_* {R}/c_* {R}/d_* 2>/dev/null | sort -rh

df -h NAS_VOLUME | tail -1
'''

out, err = run(cmd)
print(out)
client.close()
