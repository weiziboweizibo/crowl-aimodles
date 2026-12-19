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

echo "=== $(date) ==="
echo "Disk: $(df -h NAS_VOLUME | tail -1 | awk '{print $3 " used / " $2 " total"}')"

TOTAL=0
for f in $(find "$RAW" -type f 2>/dev/null); do
    sz=$(stat -c%s "$f" 2>/dev/null || echo 0)
    TOTAL=$((TOTAL + sz))
done
echo "Total downloaded: $(( TOTAL / 1048576 )) MB ($(( TOTAL / 1073741824 )) GB)"
echo "Curl count: $(ps aux | grep 'curl.*-o' | grep -v grep | wc -l)"

echo ""
echo "--- Files >1MB ---"
find "$RAW" -type f -size +1048576 2>/dev/null | while IFS= read -r f; do
    sz=$(stat -c%s "$f" 2>/dev/null || echo 0)
    printf "%10d MB  %s\n" $((sz/1048576)) "$(echo $f | sed "s|$RAW/||")"
done | sort -rn | head -20 || echo "(none)"

echo ""
echo "--- Growing files (modified <2min ago) ---"
find "$RAW" -type f -mmin -2 2>/dev/null | while IFS= read -r f; do
    sz=$(stat -c%s "$f" 2>/dev/null || echo 0)
    [ "$sz" -gt 100000 ] && printf "%10d KB  %s\n" $((sz/1024)) "$(echo $f | sed "s|$RAW/||")"
done | sort -rn | head -15 || echo "(none growing)"

echo ""
echo "--- Phase sizes ---"
du -sh "$RAW"/phase_* 2>/dev/null
'''

b64 = base64.b64encode(check.encode('utf-8')).decode('ascii')
out, err = run(f'echo "{b64}" | base64 -d | bash 2>/dev/null', 60)
print(out)
client.close()