import paramiko
import base64

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

def run(cmd, t=60):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

check = r'''
echo "=== ARIA2C CHECK ==="
echo ""
echo "[1] Version:"
aria2c --version 2>/dev/null | head -3 || echo "NOT FOUND in PATH"

echo ""
echo "[2] Location:"
which aria2c 2>/dev/null || echo "not in path"
find / -name "aria2c" -type f 2>/dev/null | head -5

echo ""
echo "[3] Running process:"
ps aux | grep aria2c | grep -v grep

echo ""
echo "[4] RPC port check (6800):"
ss -tlnp | grep 6800 2>/dev/null || netstat -tlnp 2>/dev/null | grep 6800 || echo "no RPC listener"

echo ""
echo "[5] Config files:"
find /etc /REDACTED_HOME /home NAS_VOLUME -name "aria2*" -type f 2>/dev/null | head -10

echo ""
echo "[6] Current download speed test with aria2c (multi-thread):"
timeout 20 aria2c -x 16 -s 16 --max-connection-per-server=16 \
    --check-certificate=false \
    --summary-interval=3 \
    -d /tmp -o aria2_speed_test.bin \
    "https://openslr.magicdatatech.com/resources/12/info.txt" 2>&1
rm -f /tmp/aria2_speed_test.bin

echo ""
echo "[7] Current curl processes to kill:"
ps aux | grep 'curl.*-o' | grep -v grep | wc -l
'''

b64 = base64.b64encode(check.encode('utf-8')).decode('ascii')
out, err = run(f'echo "{b64}" | base64 -d | bash 2>/dev/null', 90)
print(out)

client.close()