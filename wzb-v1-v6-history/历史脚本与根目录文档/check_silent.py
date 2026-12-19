import paramiko
import base64

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

def run(cmd, t=60):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

# Completely silent check - no progress bar interference
check = r'''
SD=$(find NAS_VOLUME -name "00_setup_nas.sh" -type f 2>/dev/null | head -1 | xargs dirname 2>/dev/null)
DD=$(dirname "$SD")
RAW="$DD/raw"
LOGS="$DD/logs"

echo "TIME: $(date)"
echo "DISK: $(df -h NAS_VOLUME | tail -1 | awk '{print $4 " free / " $2 " total"}')"
echo ""

TOTAL_BYTES=$(find "$RAW" -type f -exec stat -c%s {} + 2>/dev/null | awk '{s+=$1} END{print s+0}')
[ -z "$TOTAL_BYTES" ] && TOTAL_BYTES=0
echo "RAW_TOTAL: $(( TOTAL_BYTES / 1048576 )) MB ($(( TOTAL_BYTES / 1073741824 )) GB)"
echo ""

echo "CURL_COUNT: $(ps aux | grep curl | grep -v grep | wc -l)"

echo ""
echo "--- FILES >1MB ---"
find "$RAW" -type f -size +1048576 2>/dev/null | while IFS= read -r f; do
    sz=$(stat -c%s "$f" 2>/dev/null || echo 0)
    printf "%10dMB  %s\n" "$((sz/1048576))" "$(echo $f | sed 's|'"$RAW"'/||')"
done | sort -rn

echo ""
echo "--- FILES 0-1MB (count) ---"
find "$RAW" -type f -size +0 -size -1048576 2>/dev/null | wc -l

echo ""
echo "--- PHASE DIRS ---"
for d in phase_a_audio phase_b_text phase_c_code phase_d_dialect; do
    sz=$(du -sb "$RAW/$d" 2>/dev/null | awk '{print $1}')
    [ -z "$sz" ] && sz=0
    fc=$(find "$RAW/$d" -type f 2>/dev/null | wc -l)
    echo "  $d: $((sz/1048576)) MB ($fc files)"
done

echo ""
echo "--- LOG: last 5 lines (no progress) ---"
tail -5 "$LOGS/v42_download.log" 2>/dev/null | grep -v '^#' | grep -v '\-\-' | head -5
'''

b64 = base64.b64encode(check.encode('utf-8')).decode('ascii')
out, err = run(f'echo "{b64}" | base64 -d | bash 2>/dev/null', 60)
print(out)

client.close()