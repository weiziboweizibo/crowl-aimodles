import paramiko, time

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=30):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

R = 'NAS_VOLUME/科研素材/v42_infinite_dataset/raw'
LOGS = 'NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs'

# Part 1: V15 fixed datasets
out, err = run(r'''
echo "=== V15 FIXED DATASETS ==="
for pair in \
    "ESC-50:a3_music_env/esc50" \
    "HiFi-TTS:a2_tts_parallel/hifi_tts_new" \
    "CodeAlpaca:c_code/codealpaca_fix" \
    "RefineCode:c_code/refinecode_fix" \
    "CantoneseASR:d_dialects/cantonese_asr_fix" \
    "HPLT3.0:b_text/hplt_3.0"; do
    name="${pair%%:*}"
    path="''' + R + '''/${pair##*:}"
    if [ -d "$path" ]; then
        sz=$(du -sh "$path" 2>/dev/null | awk '{print $1}')
        fc=$(find "$path" -type f 2>/dev/null | wc -l)
        printf "  %-16s %8s  (%d files)\n" "$name:" "$sz" "$fc"
    else
        echo "  $name: NOT CREATED"
    fi
done
''')
print(out)

# Part 2: HF processes detail
out, err = run(r'''
echo "=== HF PROCESS TARGETS ==="
ps aux | grep 'hf download' | grep -v grep | while read line; do
    pid=$(echo "$line" | awk '{print $2}')
    cpu=$(echo "$line" | awk '{print $3}')
    cmdline=$(cat /proc/$pid/cmdline 2>/dev/null | tr '\0' ' ')
    target=$(echo "$cmdline" | sed 's/.*download //' | sed 's/ .*//')
    printf "  PID=%-8s CPU=%4s%%  %s\n" "$pid" "${cpu}%" "$target"
done
''')
print("\n" + out)

# Part 3: Wiki progress + totals
out, err = run(r'''
echo "=== WIKI PROGRESS ==="
echo "Completed (>10MB):"
ls -lhS ''' + R + '''/b_text/wiki_[a-z]*.xml.bz2 2>/dev/null | grep -v test | awk '$5+0 > 10485760 {printf "  %6s  %s\n",$5,$9}' | head -12 || echo "  (none)"
echo ""
echo "wiki_en downloading:"
F=''' + R + '''/b_text/wiki_en.xml.bz2'
[ -f "$F" ] && echo "  $(stat -c%s "$F") bytes ($(( $(stat -c%s "$F") / 1048576 )) MB)" || echo "  not found"

echo ""
echo "=== PHASE TOTALS ==="
du -sh ''' + R + '''/a_a1_zh_dialogue ''' + R + '''/a2_tts_parallel ''' + R + '''/a_a1_multi_dialogue ''' + R + '''/b_text ''' + R + '''/c_code ''' + R + '''/d_dialects 2>/dev/null | sort -rh

echo ""
df -h NAS_VOLUME | tail -1
''')
print("\n" + out)

client.close()
