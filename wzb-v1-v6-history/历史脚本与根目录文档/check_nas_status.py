import paramiko
import base64

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)
print('[+] Connected to NAS')

def run(cmd, t=60):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

# Check comprehensive status
check = '''
SD=$(find NAS_VOLUME -name "00_setup_nas.sh" -type f 2>/dev/null | head -1 | xargs dirname 2>/dev/null)
if [ -z "$SD" ]; then echo "NO_SETUP_SCRIPT_FOUND"; exit 1; fi
DD=$(dirname "$SD")
RAW="$DD/raw"
LOGS="$DD/logs"

echo "=== NAS Storage ==="
df -h NAS_VOLUME 2>/dev/null || df -h | grep volume
echo ""
echo "=== Data Directory ==="
ls -la "$DD" 2>/dev/null || echo NO_DATA_DIR
echo ""
echo "=== Active Downloads (curl/wget) ==="
ps aux | grep -E "(curl|wget|download)" | grep -v grep | head -20 || echo NONE
echo ""
echo "=== Disk Usage by Top Dirs ==="
du -sh "$DD"/*/ 2>/dev/null | sort -rh | head -15 || echo EMPTY
echo ""
echo "=== Downloaded Files > 1MB (sorted by size) ==="
find "$RAW" -type f -size +1048576 2>/dev/null | while IFS= read -r f; do
    sz=$(stat -c%s "$f" 2>/dev/null || echo 0)
    [ "$sz" -gt 1048576 ] && printf "%12d MB  %s\n" $((sz/1048576)) "$(echo $f | sed "s|$RAW/||")"
done | sort -rn | head -30 || echo NO_LARGE_FILES
echo ""
echo "=== Total Downloaded Size ==="
du -sh "$RAW" 2>/dev/null || echo 0
echo ""
echo "=== Recent Logs ==="
for f in $(find "$LOGS" -name "*.log" -mmin -30 2>/dev/null | head -5); do
    echo "--- $f ---"
    tail -10 "$f" 2>/dev/null
done
'''

b64 = base64.b64encode(check.encode('utf-8')).decode('ascii')
out, err = run(f'echo "{b64}" | base64 -d | bash', 90)
print(out)
if err:
    print('STDERR:', err[:500])

client.close()
print('\n[+] Done')