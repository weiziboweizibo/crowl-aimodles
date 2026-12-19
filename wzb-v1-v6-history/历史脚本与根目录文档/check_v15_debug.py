import paramiko, time

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=30):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

out, err = run(r'''
export PATH="$HOME/.local/bin:$PATH"
LOGS="NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs"

echo "=== V15 LAUNCH LOG ==="
tail -30 "$LOGS/v15_launch.log" 2>/dev/null || echo "(no log)"

echo ""
echo "=== V15 HF LOG (last 20 lines) ==="
tail -20 "$LOGS/aria2_v15_hf.log" 2>/dev/null || echo "(no hf log)"

echo ""
echo "=== Check: are the NEW repos actually downloadable? ==="
for repo in ashraq/esc50 MikhailT/hifi-tts HuggingFaceH4/CodeAlpaca_20K longmaodata/Cantonese-ASR OpenCoder-LLM/RefineCode-code-corpus-meta HPLT/HPLT3.0; do
    echo "--- $repo ---"
    timeout 10 hf download "$repo" --repo-type dataset --local-dir "/tmp/test_v15_$(echo $repo | tr '/' '_')" --dry-run 2>&1 | head -5
    echo "  exit=$?"
done

echo ""
echo "=== Wiki EN status ==="
F="NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/wiki_en.xml.bz2"
if [ -f "$F" ]; then echo "Size: $(stat -c%s "$F") bytes"; else echo "NOT FOUND"; fi
# Check wiki error log for en
tail -5 "$LOGS/wiki_en_err.log" 2>/dev/null || echo "(no err log)"
''')
print(out)
client.close()
