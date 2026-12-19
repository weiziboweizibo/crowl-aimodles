import paramiko, time

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=60):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

out, err = run(r'''
export PATH="$HOME/.local/bin:$PATH"

echo "=== DIAG-1: Why Wikipedia fails? ==="
mkdir -p NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text
echo "Test direct aria2c wiki download:"
env LD_LIBRARY_PATH=NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib \
    NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c \
    --check-certificate=false --max-tries=3 --timeout=30 -s 1 \
    -d NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text \
    -o "wiki_test_en.xml.bz2" \
    "https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles.xml.bz2" \
    2>&1 | tail -10
ls -lh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/wiki_test_en* 2>/dev/null || echo "NO FILE CREATED"

echo ""
echo "=== DIAG-2: Why no HF processes? ==="
echo "Test hf command directly:"
hf download loubnabob/codeparrot --repo-type dataset \
    --local-dir NAS_VOLUME/科研素材/v42_infinite_dataset/raw/.test_hf2 \
    --resume-download 2>&1 | head -15 &
HFPID=$!
sleep 10
echo "--- Is hf process running? ---"
ps aux | grep $HFPID | grep -v grep || echo "Process exited"
kill $HFPID 2>/dev/null
ls NAS_VOLUME/科研素材/v42_infinite_dataset/raw/.test_hf2/ 2>/dev/null | head -5 || echo "(empty)"

echo ""
echo "=== DIAG-3: Which OSLR files are MISSING (need download)? ==="
echo "Files that DONT exist yet (should be downloading):"
for entry in \
    "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/a_a1_zh_dialogue/aishell1.tgz" \
    "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/a_a1_en_dialogue/ls_train-clean-100.tar.gz" \
    "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/a_a1_multi_dialogue/korean_zeroth.tar.gz" \
    "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/a2_tts_parallel/lt_train-clean-100.tar.gz"; do
    if [ ! -f "$entry" ]; then
        echo "  MISSING: $(basename "$entry")"
    else
        sz=$(stat -c%s "$entry")
        echo "  EXISTS: $(basename "$entry") ($((sz/1048576)) MB)"
    fi
done

echo ""
echo "=== DIAG-4: Total data per phase ==="
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/*/ 2>/dev/null | sort -rh
''')
print(out)
client.close()
