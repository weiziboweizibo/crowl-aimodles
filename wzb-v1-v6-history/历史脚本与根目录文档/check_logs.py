import paramiko, time

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=30):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

LOGS = 'NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs'

out, err = run(f'''
echo "=== V12 log ==="
tail -20 {LOGS}/aria2_v12.log 2>/dev/null || echo "(no v12 log)"

echo ""
echo "=== V12 HF log ==="
tail -30 {LOGS}/aria2_v12_hf.log 2>/dev/null || echo "(no v12 hf log)"

echo ""
echo "=== Individual wiki logs ==="
ls {LOGS}/wiki_*.log 2>/dev/null | head -5
for f in $(ls {LOGS}/wiki_en.log {LOGS}/wiki_zh.log {LOGS}/wiki_de.log 2>/dev/null); do
    echo "--- $(basename $f) ---"
    tail -5 "$f" 2>/dev/null
done

echo ""
echo "=== V11 HF log (from earlier) ==="
tail -15 {LOGS}/aria2_v11_hf.log 2>/dev/null || echo "(no v11 hf log)"

echo ""
echo "=== Test hf download manually (see error) ==="
export PATH="$HOME/.local/bin:$PATH"
export HF_ENDPOINT=https://hf-mirror.com
timeout 10 hf download bigcode/the-stack-v2 --repo-type dataset \
    --local-dir /tmp/hf_test_stack \
    2>&1 | head -20
echo "exit: $?"

echo ""
echo "=== Test curl wiki manually (see error) ==="
timeout 10 curl -k -L -o /tmp/wiki_test2.bz2 \
    "https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles.xml.bz2" \
    2>&1 | head -10
echo "exit: $?"
ls -lh /tmp/wiki_test2* 2>/dev/null
''')
print(out)
client.close()
