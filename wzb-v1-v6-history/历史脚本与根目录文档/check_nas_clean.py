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
echo "[TOTAL SIZE]"
du -sh "$RAW" 2>/dev/null || echo "0"
echo ""
echo "[ACTIVE DOWNLOADS: $(ps aux | grep -E 'curl|wget' | grep -v grep | wc -l)]"
ps aux | grep -E 'curl|wget' | grep -v grep | head -10 || echo "NONE"
echo ""
echo "[FILES > 5MB (sorted by size)]"
find "$RAW" -type f -size +5242880 2>/dev/null | while IFS= read -r f; do
    sz=$(stat -c%s "$f" 2>/dev/null || echo 0)
    [ "$sz" -gt 5242880 ] && printf "%12d MB  %s\n" $((sz/1048576)) "$(echo $f | sed "s|$RAW/||")"
done | sort -rn | head -25 || echo "(none yet)"
echo ""
echo "[DIR SIZES]"
du -sh "$RAW"/*/ 2>/dev/null | sort -rh | head -15 || echo "(empty)"
echo ""
echo "[DOWNLOAD LOG - last 20 success/fail lines]"
grep -E "(OK|FAIL)" "$LOGS/download_2tb.log" 2>/dev/null | tail -20 || echo "(no log)"
'''

b64 = base64.b64encode(check.encode('utf-8')).decode('ascii')
out, err = run(f'echo "{b64}" | base64 -d | bash', 90)
print(out)
if err:
    print('STDERR:', err[:300])

client.close()