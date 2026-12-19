import paramiko
import base64

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)
print('[+] Connected')

def run(cmd, t=60):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

# Check progress
check = '''
SD=$(find NAS_VOLUME -name "00_setup_nas.sh" -type f 2>/dev/null | head -1 | xargs dirname 2>/dev/null)
DD=$(dirname "$SD")
RAW="$DD/raw"
LOGS="$DD/logs"

echo "=== Time: $(date) ==="
echo ""
echo "=== Active curl/wget processes ==="
ps aux | grep -E "(curl|wget)" | grep -v grep | head -20 || echo NONE
echo ""
echo "=== Total downloaded size ==="
du -sh "$RAW" 2>/dev/null || echo 0
echo ""
echo "=== All files > 5MB (sorted by size) ==="
find "$RAW" -type f -size +5242880 2>/dev/null | while IFS= read -r f; do
    sz=$(stat -c%s "$f" 2>/dev/null || echo 0)
    [ "$sz" -gt 5242880 ] && printf "%12d MB  %s\n" $((sz/1048576)) "$(echo $f | sed "s|$RAW/||")"
done | sort -rn | head -30 || echo NO_LARGE_FILES
echo ""
echo "=== Disk usage ==="
df -h NAS_VOLUME | tail -1
echo ""
echo "=== Recent log (last 40 lines) ==="
tail -40 "$LOGS/2tb_full_output.log" 2>/dev/null || echo NO_LOG
echo ""
echo "=== Download log (last 30 lines) ==="
tail -30 "$LOGS/download_2tb.log" 2>/dev/null || echo NO_DL_LOG
'''

b64 = base64.b64encode(check.encode('utf-8')).decode('ascii')
out, err = run(f'echo "{b64}" | base64 -d | bash', 90)
print(out)

client.close()