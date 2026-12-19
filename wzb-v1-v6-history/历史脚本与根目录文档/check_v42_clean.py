import paramiko
import base64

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
df -h NAS_VOLUME | tail -1
echo ""

echo "=== PHASE SIZES ==="
du -sh "$RAW/phase_a_audio" "$RAW/phase_b_text" "$RAW/phase_c_code" "$RAW/phase_d_dialect" 2>/dev/null
echo ""
du -sh "$RAW" 2>/dev/null
echo ""

echo "=== ACTIVE CURL: $(ps aux | grep curl | grep -v grep | wc -l) | WGET: $(ps aux | grep wget | grep -v grep | wc -l) ==="

echo ""
echo "=== FILES >10MB (size sorted) ==="
find "$RAW" -type f -size +10485760 2>/dev/null | while IFS= read -r f; do
    sz=$(stat -c%s "$f" 2>/dev/null || echo 0)
    [ "$sz" -gt 10485760 ] && printf "%12d MB  %s\n" $((sz/1048576)) "$(echo $f | sed "s|$RAW/||")"
done | sort -rn | head -25 || echo "(none >10MB)"
echo ""

echo "=== SUBDIR SIZES (phase_a_audio) ==="
du -sh "$RAW/phase_a_audio"/*/ 2>/dev/null | sort -rh | head -15 || echo "(empty)"

echo ""
echo "=== LOG SUMMARY (grep OK/FAIL) ==="
echo "OK: $(grep -c '<< OK' '$LOGS/v42_download.log' 2>/dev/null || echo 0)"
echo "FAIL: $(grep -c '<< FAIL' '$LOGS/v42_download.log' 2>/dev/null || echo 0)"
echo "HF_OK: $(grep -c '<< HF OK' '$LOGS/v42_download.log' 2>/dev/null || echo 0)"
echo "HF_FAIL: $(grep -c '<< HF FAIL' '$LOGS/v42_download.log' 2>/dev/null || echo 0)"
echo ""
echo "--- Last 15 OK/FAIL lines ---"
grep -E '(OK|FAIL)' "$LOGS/v42_download.log" 2>/dev/null | tail -15
'''

b64 = base64.b64encode(check.encode('utf-8')).decode('ascii')
out, err = run(f'echo "{b64}" | base64 -d | bash', 90)
print(out)

client.close()