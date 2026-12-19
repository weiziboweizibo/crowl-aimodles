import paramiko, time

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=30):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

out, err = run(r'''
export PATH="$HOME/.local/bin:$PATH"

echo "=== 1: Wiki error log ==="
tail -10 NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/aria2_v11_wiki.log 2>/dev/null || echo "(no wiki log)"

echo ""
echo "=== 2: HF log ==="
tail -10 NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/aria2_v11_hf.log 2>/dev/null || echo "(no hf log)"

echo ""
echo "=== 3: OSLR log (errors?) ==="
tail -10 NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/aria2_v11_oslr.log 2>/dev/null || echo "(no oslr log)"

echo ""
echo "=== 4: Missing OSLR files (should be downloading) ==="
for f in \
    NAS_VOLUME/科研素材/v42_infinite_dataset/raw/a_a1_zh_dialogue/aishell1.tgz \
    NAS_VOLUME/科研素材/v42_infinite_dataset/raw/a_a1_en_dialogue/ls_train-clean-100.tar.gz \
    NAS_VOLUME/科研素材/v42_infinite_dataset/raw/a_a1_multi_dialogue/korean_zeroth.tar.gz; do
    [ ! -f "$f" ] && echo "  MISSING: $(basename $f)"
done
echo "(empty = all exist)"

echo ""
echo "=== 5: Phase sizes ==="
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/*/ 2>/dev/null | sort -rh | head -12

echo ""
echo "=== 6: Quick curl test to wikipedia (3 sec) ==="
curl -s -I --max-time 5 "https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles.xml.bz2" 2>&1 | head -5

echo ""
echo "=== 7: hf CLI version ==="
hf --version 2>&1 | head -2

echo ""
echo "=== 8: Running procs ==="
ps aux | grep -E 'aria2c.*-d|hf download' | grep -v grep | wc -l
echo "total download procs"
''')
print(out)
client.close()
