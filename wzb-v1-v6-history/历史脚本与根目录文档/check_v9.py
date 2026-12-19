import paramiko, time

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=60):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

DD = 'NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts'
RAW = 'NAS_VOLUME/科研素材/v42_infinite_dataset/raw'

out, err = run(f'''
echo "=== V9 log (last 40 lines - check B/C/D phases) ==="
tail -40 {DD}/logs/aria2_v9.log 2>/dev/null || echo "(no v9 log)"
echo ""
echo "=== All phase dirs ==="
du -sh {RAW}/*/ 2>/dev/null | sort -rh
echo ""
echo "=== Phase-B text data ==="
ls -la {RAW}/b_text/ 2>/dev/null | head -15 || echo "(not started)"
du -sh {RAW}/b_text/* 2>/dev/null | sort -rh | head -10
echo ""
echo "=== Phase-C code data ==="
ls -la {RAW}/c_code/ 2>/dev/null | head -15 || echo "(not started)"
du -sh {RAW}/c_code/* 2>/dev/null | sort -rh | head-10
echo ""
echo "=== Phase-D dialects ==="
ls -la {RAW}/d_dialects/ 2>/dev/null | head -10 || echo "(not started)"
echo ""
echo "=== Network speed (10s sample) ==="
R1=$(cat /proc/net/dev | grep eth0 | awk '{{print $2}}')
sleep 10
R2=$(cat /proc/net/dev | grep eth0 | awk '{{print $2}}')
DIFF=$((R2-R1))
if [ $DIFF -gt 0 ]; then
    echo "RX: $((DIFF/1048576)) MB in 10s (~$((DIFF/1048576*6)) MB/min)"
else
    echo "No RX growth in 10s"
fi
echo ""
echo "=== Total data ==="
TOTAL=0; fc=0
for f in $(find {RAW} -type f 2>/dev/null); do sz=$(stat -c%s "$f" 2>/dev/null||echo 0); TOTAL=$((TOTAL+sz)); fc=$((fc+1)); done
echo "$((TOTAL/1073741824)) GB total ($fc files)"
''')
print(out)
client.close()
