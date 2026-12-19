import paramiko
import base64

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

def run(cmd, t=60):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

# Deep diagnosis
check = r'''
SD=$(find NAS_VOLUME -name "00_setup_nas.sh" -type f 2>/dev/null | head -1 | xargs dirname 2>/dev/null)
DD=$(dirname "$SD")
RAW="$DD/raw"
LOGS="$DD/logs"

echo "=== DIAGNOSIS ==="
echo "Time: $(date)"

# 1. Check if ANY files exist anywhere under raw
echo ""
echo "--- ALL FILES under raw (including hidden/empty) ---"
find "$RAW" -type f 2>/dev/null | head -30 || echo "(none)"

# 2. Check curl processes - what are they ACTUALLY doing?
echo ""
echo "--- CURL PROCESSES detail ---"
for pid in $(ps aux | grep 'curl.*-o\|--output' | grep -v grep | awk '{print $2}' | head -10); do
    # Get command line
    cmdline=$(cat /proc/$pid/cmdline 2>/dev/null | tr '\0' '|')
    echo "PID=$pid CMD=$cmdline"

    # Check open file descriptors
    ls -la /proc/$pid/fd/ 2>/dev/null | grep -E '\.(tar|tgz|gz|bz2|zip|parquet|iso|exe|sh)' | head -5
done

# 3. Check if curl is writing to stdout instead of -o file
echo ""
echo "--- Check for .curl_* temp files ---"
find /tmp -name ".curl*" -type f 2>/dev/null | head -10
find "$RAW" -name ".*" -type f 2>/dev/null | head -10

# 4. Test a simple OpenSLR download RIGHT NOW
echo ""
echo "--- LIVE TEST: OpenSLR CN mirror ---"
timeout 15 curl -fLk -o /tmp/test_oslr.bin \
    "https://openslr.magicdatatech.com/resources/12/info.txt" 2>&1
echo "Exit: $?"
ls -la /tmp/test_oslr.bin 2>/dev/null
cat /tmp/test_oslr.bin 2>/dev/null | head -5
rm -f /tmp/test_oslr.bin

# 5. Test Wikipedia download
echo ""
echo "--- LIVE TEST: Wikipedia ---"
timeout 15 curl -fL -o /tmp/test_wiki.bin \
    "https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles.xml.bz2" \
    --range 0-9999 2>&1
echo "Exit: $?"
ls -la /tmp/test_wiki.bin 2>/dev/null
rm -f /tmp/test_wiki.bin

# 6. Check v42_output.log for errors
echo ""
echo "--- v42_output.log last 20 lines ---"
tail -20 "$LOGS/v42_output.log" 2>/dev/null | grep -v '\-\-' | grep -v '^#' | grep -v '^\s*[=#-]' | head -20
'''

b64 = base64.b64encode(check.encode('utf-8')).decode('ascii')
out, err = run(f'echo "{b64}" | base64 -d | bash 2>/dev/null', 90)
print(out)

client.close()