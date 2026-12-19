import paramiko
import base64

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

def run(cmd, t=60):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

debug = r'''
LOGS="NAS_VOLUME/科研素材/v42_infinite_dataset/logs"

echo "=== ARIA2 PHASEA OUTPUT (last 30 lines) ==="
tail -30 "$LOGS/aria2_phaseA.out" 2>/dev/null || echo "(no out)"

echo ""
echo "=== ARIA2 PHASEA LOG (last 20 error lines) ==="
grep -i "error\|fail\|exception\|cannot" "$LOGS/aria2_phaseA.log" 2>/dev/null | tail -20

echo ""
echo "=== ARIA2 PHASEB OUTPUT ==="
tail -15 "$LOGS/aria2_phaseB.out" 2>/dev/null || echo "(no out)"

echo ""
echo "=== ARIA2 PHASEC OUTPUT ==="
tail -10 "$LOGS/aria2_phaseC.out" 2>/dev/null || echo "(no out)"

echo ""
echo "=== ARIA2 PHASED OUTPUT ==="
tail -10 "$LOGS/aria2_phaseD.out" 2>/dev/null || echo "(no out)"

echo ""
echo "=== LIST FILE FORMAT CHECK (first 5 lines) ==="
head -5 /tmp/aria2_list_a.txt 2>/dev/null | cat -A | head -5

echo ""
echo "=== Test: can aria2c read the list file? ==="
ARIA2='NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c'
LIBDIR='NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib'
env LD_LIBRARY_PATH="$LIBDIR" $ARIA2 --check-certificate=false \
    -i /tmp/aria2_list_a.txt \
    --dry-run=true \
    2>&1 | head -20
'''

b64 = base64.b64encode(debug.encode('utf-8')).decode('ascii')
out, err = run(f'echo "{b64}" | base64 -d | bash 2>/dev/null', 90)
print(out)
if err:
    print('STDERR:', err[:500])

client.close()