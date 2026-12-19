import paramiko
import base64

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)
print('[+] Connected')

def run(cmd, t=60):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

# Step 1: Kill ALL download processes + clean data
cleanup = '''
SD=$(find NAS_VOLUME -name "00_setup_nas.sh" -type f 2>/dev/null | head -1 | xargs dirname 2>/dev/null)
DD=$(dirname "$SD")
RAW="$DD/raw"
LOGS="$DD/logs"

echo "=== STEP 1: Killing all curl/wget processes ==="
pkill -f "curl.*download" 2>/dev/null && echo "Killed curl processes" || echo "No curl to kill"
pkill -f "wget" 2>/dev/null && echo "Killed wget processes" || echo "No wget to kill"
pkill -f "download_2tb\|download_fixed\|download_final" 2>/dev/null || true
sleep 2

echo ""
echo "=== STEP 2: Remaining processes ==="
ps aux | grep -E "(curl|wget)" | grep -v grep || echo "ALL CLEAN"

echo ""
echo "=== STEP 3: Current data size before deletion ==="
du -sh "$RAW" 2>/dev/null || echo "0"
echo ""

echo "=== STEP 4: Deleting all downloaded data ==="
if [ -d "$RAW" ]; then
    find "$RAW" -type f | wc -l
    rm -rf "$RAW"/*
    echo "All files in raw/ deleted"
else
    echo "raw dir not found"
fi

# Also clean logs
rm -f "$LOGS"/*.log "$LOGS"/.* 2>/dev/null
echo "Logs cleaned"

echo ""
echo "=== AFTER CLEANUP ==="
du -sh "$RAW" 2>/dev/null || echo "0"
ls -la "$RAW" 2>/dev/null || echo "empty"
df -h NAS_VOLUME | tail -1
'''

b64 = base64.b64encode(cleanup.encode('utf-8')).decode('ascii')
out, err = run(f'echo "{b64}" | base64 -d | bash', 60)
print(out)
if err:
    print('STDERR:', err[:300])

client.close()
print('\n[+] Cleanup complete')