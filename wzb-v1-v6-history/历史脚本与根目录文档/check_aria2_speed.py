import paramiko
import base64

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

def run(cmd, t=60):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

check = r'''
ARIA2='NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c'
LIBDIR='NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib'

echo "=== ARIA2C FIX CHECK ==="
echo ""

echo "[1] Find libaria2.so:"
find NAS_VOLUME/@appstore/com.ugreen.downloadmgr -name "libaria2*" 2>/dev/null
find NAS_VOLUME/@appstore -name "libaria2*" 2>/dev/null
ldconfig -p 2>/dev/null | grep aria2 || echo "not in ldconfig"

echo ""
echo "[2] Test aria2c with LD_LIBRARY_PATH:"
LD_LIBRARY_PATH="$LIBDIR" $ARIA2 --version 2>&1 | head -2 || echo "STILL FAIL"

echo ""
echo "[3] Running aria2c processes:"
ps aux | grep aria2c | grep -v grep

echo ""
echo "[4] Download progress (30s after launch):"
SD=$(find NAS_VOLUME -name "00_setup_nas.sh" -type f 2>/dev/null | head -1 | xargs dirname 2>/dev/null)
DD=$(dirname "$SD")
RAW="$DD/raw"

TOTAL=0
for f in $(find "$RAW" -type f 2>/dev/null); do
    sz=$(stat -c%s "$f" 2>/dev/null || echo 0)
    TOTAL=$((TOTAL + sz))
done
echo "Total: $(( TOTAL/1048576 )) MB ($(( TOTAL/1073741824 )) GB)"

echo ""
echo "--- Files >50MB ---"
find "$RAW" -type f -size +52428800 2>/dev/null | while IFS= read -r f; do
    sz=$(stat -c%s "$f")
    printf "%10d MB  %s\n" $((sz/1048576)) "$(echo $f | sed "s|$RAW/||")"
done | sort -rn | head -20

echo ""
echo "--- Dir sizes ---"
du -sh "$RAW"/phase_* 2>/dev/null

echo ""
echo "--- Disk ---"
df -h NAS_VOLUME | tail -1
'''

b64 = base64.b64encode(check.encode('utf-8')).decode('ascii')
out, err = run(f'echo "{b64}" | base64 -d | bash 2>/dev/null', 90)
print(out)

client.close()