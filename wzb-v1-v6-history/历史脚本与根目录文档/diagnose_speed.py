import paramiko
import base64

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

def run(cmd, t=60):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

diag = r'''
SD=$(find NAS_VOLUME -name "00_setup_nas.sh" -type f 2>/dev/null | head -1 | xargs dirname 2>/dev/null)
DD=$(dirname "$SD")
RAW="$DD/raw"
ARIA2='NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c'
LIBDIR='NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib'

echo "=== SPEED DIAGNOSIS ==="
echo "Time: $(date)"

echo ""
echo "[1] Active aria2c processes:"
ps aux | grep "$ARIA2" | grep -v grep | grep -v 7748 || echo "NONE RUNNING"

echo ""
echo "[2] Active downloads by file growth (last 60s):"
# Find files that grew in last 60 seconds
find "$RAW" -type f -mmin -1 -size +1048576 2>/dev/null | while IFS= read -r f; do
    sz=$(stat -c%s "$f")
    printf "%10d KB  %s\n" $((sz/1024)) "$(echo $f | sed "s|$RAW/||")"
done | sort -rn | head -15 || echo "(no growing large files)"

echo ""
echo "[3] Speed test: OpenSLR CN mirror (single thread):"
timeout 10 curl -fLk -o /dev/null \
    --max-time 8 -w "speed: %{speed_download} bytes/sec, time: %{time_total}s\n" \
    "https://openslr.magicdatatech.com/resources/12/train-clean-360.tar.gz" \
    -r 0-1048575 2>&1 || echo "curl test failed"

echo ""
echo "[4] Speed test: Wikipedia (single thread):"
timeout 10 curl -fL -o /dev/null \
    --max-time 8 -w "speed: %{speed_download} bytes/sec, time: %{time_total}s\n" \
    "https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles.xml.bz2" \
    -r 0-1048575 2>&1 || echo "wiki curl failed"

echo ""
echo "[5] Speed test: Google CDN (Android Studio):"
timeout 10 curl -fL -o /dev/null \
    --max-time 8 -w "speed: %{speed_download} bytes/sec, time: %{time_total}s\n" \
    "https://dl.google.com/android/studio/install/2024.2.1.11/android-studio-2024.2.1.11-windows.exe" \
    -r 0-1048575 2>&1 || echo "google cdn failed"

echo ""
echo "[6] Speed test: GitHub releases:"
timeout 10 curl -fL -o /dev/null \
    --max-time 8 -w "speed: %{speed_download} bytes/sec, time: %{time_total}s\n" \
    "https://github.com/llvm/llvm-project/releases/download/llvmorg-18.1.0/clang+llvm-18.1.0-aarch64-linux-gnu.tar.xz" \
    -r 0-1048575 2>&1 || echo "github failed"

echo ""
echo "[7] Total data and disk:"
TOTAL=0; fc=0
for f in $(find "$RAW" -type f 2>/dev/null); do sz=$(stat -c%s "$f" 2>/dev/null||echo 0); TOTAL=$((TOTAL+sz)); fc=$((fc+1)); done
echo "$((TOTAL/1048576)) MB ($((TOTAL/1073741824)) GB) in $fc files"
df -h NAS_VOLUME | tail -1

echo ""
echo "[8] Aria2 log errors recently:"
LOGS="$DD/logs"
grep -i "error\|fail\|timeout\|slow" "$LOGS/aria2_all.log" 2>/dev/null | tail -10 || echo "(none)"
'''

b64 = base64.b64encode(diag.encode('utf-8')).decode('ascii')
out, err = run(f'echo "{b64}" | base64 -d | bash', 120)
print(out)

client.close()