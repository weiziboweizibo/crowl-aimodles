import paramiko
import base64

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

def run(cmd, t=120):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

# Re-download THCHS-30 with verbose output to diagnose
cmd = '''
SD=$(find NAS_VOLUME -name "00_setup_nas.sh" -type f 2>/dev/null | head -1 | xargs dirname 2>/dev/null)
DD=$(dirname "$SD")
RAW="$DD/raw"
TARGET="$RAW/03_speech_chinese/thchs30.tgz"
URL="https://openslr.magicdatatech.com/resources/18/data_thchs30.tgz"

echo "=== Re-downloading THCHS-30 ==="
echo "Target: $TARGET"
echo "URL: $URL"
echo ""

# Remove empty file first
rm -f "$TARGET"

# Try with verbose output to see actual error
curl -vL --retry 3 --retry-delay 5 --connect-timeout 30 --max-time 7200 \
    --progress-bar -o "$TARGET" "$URL" 2>&1 | tail -20

echo ""
sz=$(stat -c%s "$TARGET" 2>/dev/null || echo 0)
echo "File size after download: $sz bytes ($((sz/1048576)) MB)"
if [ "$sz" -gt 1048576 ]; then
    echo "SUCCESS: THCHS-30 downloaded OK!"
else
    echo "FAILED: File too small or empty"
fi
'''

b64 = base64.b64encode(cmd.encode('utf-8')).decode('ascii')
out, err = run(f'echo "{b64}" | base64 -d | bash', 120)

print('=== OUTPUT ===')
print(out)
if err:
    print('\n=== STDERR ===')
    print(err[:1000])

client.close()