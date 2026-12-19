import paramiko, time

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=60):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

out, err = run(r'''
echo "=== Python environment check ==="
which python python3 pip pip3 2>/dev/null || echo "NO python found"
python --version 2>/dev/null || echo "no python"
python3 --version 2>/dev/null || echo "no python3"
ls /usr/bin/python* /usr/local/bin/python* 2>/dev/null || echo "no python binaries"

echo ""
echo "=== Check if we can install pip ==="
opkg list-installed 2>/dev/null | grep python | head -5 || echo "(no opkg)"
which wget curl 2>/dev/null

echo ""
echo "=== Wikipedia: why 0MB? ==="
F="NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/wiki_en.xml.bz2"
if [ -f "$F" ]; then
    echo "Size: $(stat -c%s "$F") bytes ($(( $(stat -c%s "$F") / 1048576 )) MB)"
    ls -la "$F"
else
    echo "File does NOT exist!"
fi
echo "--- Wiki log ---"
tail -10 NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/aria2_v10_wiki.log 2>/dev/null || echo "(no wiki log)"

echo ""
echo "=== OpenSLR: are files downloading? ==="
F="NAS_VOLUME/科研素材/v42_infinite_dataset/raw/a_a1_zh_dialogue/magicdata_train.tar.gz"
if [ -f "$F" ]; then
    echo "magicdata: $(( $(stat -c%s "$F") / 1048576 )) MB"
    [ -f "$F.aria2" ] && echo "  .aria2 exists (downloading)" || echo "  NO .aria2 (complete or stalled)"
fi

echo ""
echo "=== Active aria2c processes detail ==="
ps aux | grep 'aria2c.*-d' | grep -v grep | head -5

echo ""
echo "=== Try installing get-pip.py ==="
curl -s https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py 2>&1 && echo "Downloaded get-pip.py ($(wc -c < /tmp/get-pip.py) bytes)" || echo "Failed to download get-pip.py"
''')
print(out)
client.close()
