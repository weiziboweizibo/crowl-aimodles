import paramiko
import base64, time

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

def run(cmd, t=60):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

check = r'''
SD=$(find NAS_VOLUME -name "00_setup_nas.sh" -type f 2>/dev/null | head -1 | xargs dirname 2>/dev/null)
DD=$(dirname "$SD")
RAW="$DD/raw"
LOGS="$DD/logs"

echo "=== $(date) ==="
df -h NAS_VOLUME | tail -1 | awk '{print "Disk: "$3" used / "$2" total ("$5")"}'
echo ""

TOTAL=0; fc=0
for f in $(find "$RAW" -type f 2>/dev/null); do sz=$(stat -c%s "$f" 2>/dev/null || echo 0); TOTAL=$((TOTAL+sz)); fc=$((fc+1)); done
echo "TOTAL: $((TOTAL/1048576)) MB ($((TOTAL/1073741824)) GB) in $fc files"
echo ""

echo "ARIA2C: $(ps aux | grep aria2c | grep -v grep | grep -v 7748 | wc -l) processes"
echo ""

echo "--- PHASE SIZES ---"
du -sh "$RAW"/phase_* 2>/dev/null

echo ""
echo "--- TOP 20 FILES (>10MB) ---"
find "$RAW" -type f -size +10485760 2>/dev/null | while IFS= read -r f; do
    sz=$(stat -c%s "$f")
    printf "%12d MB  %s\n" $((sz/1048576)) "$(echo $f | sed "s|$RAW/||")"
done | sort -rn | head -20

echo ""
echo "--- GROWING (modified <3min) ---"
find "$RAW" -type f -size +1048576 -mmin -3 2>/dev/null | while IFS= read -r f; do
    sz=$(stat -c%s "$f")
    printf "%10d MB  %s\n" $((sz/1048576)) "$(echo $f | sed "s|$RAW/||")"
done | sort -rn | head -10

echo ""
echo "--- ARIA2 LOGS (errors) ---"
for L in phaseA phaseB phaseC phaseD; do
    ERR=$(grep -ci "error\|fail\|abort" "$LOGS/aria2_${L}.log" 2>/dev/null || echo 0)
    OK=$(grep -ci "complete\|OK" "$LOGS/aria2_${L}.log" 2>/dev/null || echo 0)
    echo "  $L: errors=$ERR ok=$OK"
done
'''

b64 = base64.b64encode(check.encode('utf-8')).decode('ascii')
out, err = run(f'echo "{b64}" | base64 -d | bash 2>/dev/null', 90)
print(out)

client.close()