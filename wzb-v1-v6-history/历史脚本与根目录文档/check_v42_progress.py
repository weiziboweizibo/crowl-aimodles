import paramiko
import base64

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

def run(cmd, t=60):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

check = '''
SD=$(find NAS_VOLUME -name "00_setup_nas.sh" -type f 2>/dev/null | head -1 | xargs dirname 2>/dev/null)
DD=$(dirname "$SD")
RAW="$DD/raw"
LOGS="$DD/logs"

echo "========== $(date) =========="
echo ""
echo "[DISK]"
df -h NAS_VOLUME | tail -1
echo ""

TOTAL_RAW=$(du -sb "$RAW" 2>/dev/null | awk '{print $1}')
if [ -z "$TOTAL_RAW" ] || [ "$TOTAL_RAW" -eq 0 ]; then
    TOTAL_RAW=0
fi
echo "[TOTAL RAW SIZE] $(( TOTAL_RAW / 1073741824 )) GB ($(( TOTAL_RAW / 1048576 )) MB)"
echo ""

echo "[ACTIVE: $(ps aux | grep -E 'curl|wget' | grep -v grep | wc -l) processes]"
ps aux | grep -E 'curl|wget' | grep -v grep | head -10 || echo "NONE"
echo ""

echo "========== PHASE SIZES =========="
for phase in phase_a_audio phase_b_text phase_c_code phase_d_dialect; do
    sz=$(du -sh "$RAW/$phase" 2>/dev/null | awk '{print $1}')
    echo "  $phase: $sz"
done
echo ""

echo "========== TOP 25 FILES (>5MB) =========="
find "$RAW" -type f -size +5242880 2>/dev/null | while IFS= read -r f; do
    sz=$(stat -c%s "$f" 2>/dev/null || echo 0)
    [ "$sz" -gt 5242880 ] && printf "%12d MB  %s\n" $((sz/1048576)) "$(echo $f | sed "s|$RAW/||")"
done | sort -rn | head -25 || echo "(none >5MB yet)"
echo ""

echo "========== DOWNLOAD LOG (last 30 lines) =========="
tail -30 "$LOGS/v42_download.log" 2>/dev/null || echo "(no log yet)"

echo ""
echo "========== FAIL COUNT =========="
grep -c "<< FAIL" "$LOGS/v42_download.log" 2>/dev/null || echo "0"
echo "OK count:"
grep -c "<< OK" "$LOGS/v42_download.log" 2>/dev/null || echo "0"
'''

b64 = base64.b64encode(check.encode('utf-8')).decode('ascii')
out, err = run(f'echo "{b64}" | base64 -d | bash', 90)
print(out)

client.close()