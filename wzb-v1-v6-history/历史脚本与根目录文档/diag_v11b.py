import paramiko, time

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=30):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

out, err = run(r'''
export PATH="$HOME/.local/bin:$PATH"

echo "=== What are those 2 running processes? ==="
ps aux | grep -E 'aria2c.*-d|hf|python' | grep -v grep | grep -v 7748

echo ""
echo "=== Is Wikipedia file growing? ==="
F="NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/wiki_en.xml.bz2"
if [ -f "$F" ]; then
    S1=$(stat -c%s "$F")
    echo "Size: $((S1/1048576)) MB"
else
    echo "File does NOT exist!"
fi
# Check for .aria2 control
ls -la "$F" "$F.aria2" 2>/dev/null || echo "(none)"

echo ""
echo "=== Test Wikipedia aria2c manually (5 sec test) ==="
env LD_LIBRARY_PATH=NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib \
    NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c \
    --check-certificate=false --max-tries=3 --timeout=10 -s 1 \
    -d /tmp -o "wiki_test.bz2" \
    "https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles.xml.bz2" \
    > /tmp/wiki_test_log.txt 2>&1 &
WPID=$!
sleep 5
echo "--- Process status ---"
ps aux | grep $WPID | grep -v grep || echo "Exited"
kill $WPID 2>/dev/null
echo "--- Output ---"
cat /tmp/wiki_test_log.txt | tail -10
ls -lh /tmp/wiki_test* 2>/dev/null
rm -f /tmp/wiki_test*

echo ""
echo "=== Check HF download status ==="
ls -la NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/hplt_3.0/ 2>/dev/null | head -5 || echo "(hplt_3.0 dir empty/not exist)"
ls -la NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/the_stack_v2/ 2>/dev/null | head -5 || echo "(the_stack_v2 dir empty/not exist)"

echo ""
echo "=== Try hf download directly (quick test, 15 sec) ==="
timeout 15 hf download loubnabob/codeparrot --repo-type dataset \
    --local-dir NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/codeparrot_test \
    2>&1 | head -10
echo "exit code: $?"
ls NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/codeparrot_test/ 2>/dev/null | head -5 || echo "(empty)"
''')
print(out)
client.close()
