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

echo "=== ALL FILES IN RAW (any size) ==="
find "$RAW" -type f 2>/dev/null | while IFS= read -r f; do
    sz=$(stat -c%s "$f" 2>/dev/null || echo 0)
    [ "$sz" -gt 0 ] && printf "%12d bytes (%.2f MB)  %s\n" "$sz" "$(echo "$sz" | awk '{print $1/1048576}')" "$(echo $f | sed "s|$RAW/||")"
done | sort -rn | head -30 || echo "(no files)"

echo ""
echo "=== ALL FILES COUNT ==="
find "$RAW" -type f 2>/dev/null | wc -l

echo ""
echo "=== CURL PROCESSES with their target files ==="
for pid in $(ps aux | grep 'curl.*-o' | grep -v grep | awk '{print $2}' | head -15); do
    cmdline=$(cat /proc/$pid/cmdline 2>/dev/null | tr '\0' ' ')
    outfile=$(echo "$cmdline" | grep -oE '-o [^ ]+' | sed 's/-o //')
    url=$(echo "$cmdline" | grep -oE 'https?://[^ ]+' | head -1)
    if [ -n "$outfile" ]; then
        sz=$(stat -c%s "$outfile" 2>/dev/null || echo 0)
        printf "PID %-8s %10d MB  -> %s\n" "$pid" "$((sz/1048576))" "$(echo $outfile | sed "s|$RAW/||")"
    fi
done

echo ""
echo "=== LOG last 20 lines ==="
tail -20 "$LOGS/v42_download.log" 2>/dev/null || echo "(empty)"
'''

b64 = base64.b64encode(check.encode('utf-8')).decode('ascii')
out, err = run(f'echo "{b64}" | base64 -d | bash', 90)
print(out)

client.close()