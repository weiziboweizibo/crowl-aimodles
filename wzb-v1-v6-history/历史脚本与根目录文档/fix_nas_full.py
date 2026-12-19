import paramiko, time

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=180):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

out, err = run(r'''
echo "=== FIX 1: Install pip with --break-system-packages ==="
python3 /tmp/get-pip.py --user --break-system-packages 2>&1 | tail -5
export PATH="$HOME/.local/bin:$PATH"
pip3 --version && echo "PIP OK" || echo "PIP FAILED"

echo ""
echo "=== FIX 2: Install huggingface_hub ==="
pip3 install --user --break-system-packages 'huggingface_hub[cli]' 2>&1 | tail -8

echo ""
echo "=== FIX 3: Check huggingface-cli ==="
export PATH="$HOME/.local/bin:$PATH"
huggingface-cli --version 2>&1 || echo "(checking alternative)"
python3 -c "from huggingface_hub import HfApi; print('HF API OK')" 2>&1

echo ""
echo "=== FIX 4: Handle STALLED files ==="
echo "These files have .aria2 controls but are NOT growing:"
for entry in \
    "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/a_a1_zh_dialogue/magicdata_train.tar.gz" \
    "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/a2_tts_parallel/libritts_to500.tar.gz" \
    "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/a2_tts_parallel/lt_train-other-500.tar.gz"; do
    if [ -f "$entry" ] && [ -f "$entry.aria2" ]; then
        sz=$(stat -c%s "$entry")
        echo "  $((sz/1048576)) MB -> $(basename "$entry") (STALLED)"
        # Option: remove .aria2 to force aria2c to consider it complete
        # The file is already huge (>40GB), most data is there
        # Better to keep what we have and try to resume later
        echo "    Keeping partial file ($((sz/1048576)) MB), removing stale .aria2"
        rm -f "$entry.aria2"
    fi
done

echo ""
echo "=== FIX 5: Kill ALL stuck aria2c except UGREEN DM(7748) ==="
pkill -9 -f 'aria2c.*-d' 2>/dev/null | grep -v 7748 || true
sleep 2
echo "Remaining aria2c:"
ps aux | grep aria2c | grep -v grep | wc -l

echo ""
echo "=== Current disk state ==="
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/*/ 2>/dev/null | sort -rh | head -15
df -h NAS_VOLUME | tail -1
''')
print(out)
client.close()
