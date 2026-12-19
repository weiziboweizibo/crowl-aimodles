import paramiko
import base64

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

def run(cmd, t=60):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

debug = r'''
SD=$(find NAS_VOLUME -name "00_setup_nas.sh" -type f 2>/dev/null | head -1 | xargs dirname 2>/dev/null)
DD=$(dirname "$SD")
RAW="$DD/raw"
ARIA2='NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c'
LIBDIR='NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib'
LIST_A="$D/../download_list_a.txt"

echo "=== DEBUG ARIA2C ==="

echo "[1] List file exists?"
ls -la "$LIST_A" 2>/dev/null || echo "NO LIST FILE"
echo ""

echo "[2] First 5 lines of list:"
head -5 "$LIST_A" 2>/dev/null
echo ""

echo "[3] Direct aria2c test (one file):"
export LD_LIBRARY_PATH="$LIBDIR"
timeout 30 $ARIA2 \
    --check-certificate=false \
    --split=16 --min-split-size=1M \
    --max-connection-per-server=16 \
    -d "$RAW/phase_a_audio" \
    -o test_aria2.bin \
    "https://openslr.magicdatatech.com/resources/12/info.txt" 2>&1
echo "Exit code: $?"
ls -la "$RAW/phase_a_audio/test_aria2.bin" 2>/dev/null
rm -f "$RAW/phase_a_audio/test_aria2.bin"

echo ""
echo "[4] Try batch mode with list file (first 3 lines only):"
head -3 "$LIST_A" > /tmp/test_list.txt
timeout 30 $ARIA2 \
    --check-certificate=false \
    --split=8 --min-split-size=1M \
    -i /tmp/test_list.txt \
    -d "$RAW/phase_a_audio" \
    2>&1 | head -20
echo "Exit code: $?"

echo ""
echo "[5] Check nohup output logs:"
cat "$DD/logs/aria2A_output.log" 2>/dev/null | head -30 || echo "(no output)"
cat "$DD/logs/aria2B_output.log" 2>/dev/null | head -20 || echo "(no B output)"
'''

b64 = base64.b64encode(debug.encode('utf-8')).decode('ascii')
out, err = run(f'echo "{b64}" | base64 -d | bash 2>/dev/null', 120)
print(out)
if err:
    print('STDERR:', err[:500])

client.close()