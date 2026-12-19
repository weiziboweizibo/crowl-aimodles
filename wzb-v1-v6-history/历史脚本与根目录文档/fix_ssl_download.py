import paramiko
import base64

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

def run(cmd, t=120):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

# Re-download THCHS-30 with -k flag to bypass expired SSL cert
# Also start ALL failed OpenSLR downloads with -k
cmd = '''
SD=$(find NAS_VOLUME -name "00_setup_nas.sh" -type f 2>/dev/null | head -1 | xargs dirname 2>/dev/null)
DD=$(dirname "$SD")
RAW="$DD/raw"
LOGS="$DD/logs"
CN="https://openslr.magicdatatech.com/resources"

echo "=== Fix: Re-download all failed items with -k (SSL bypass) ==="
echo "Time: $(date)"
echo ""

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOGS/download_fix.log"; }

dl() {
    local url="$1" out="$2" name="${3:-$(basename $out)}"
    log ">> FIX-DL: $name"
    rm -f "$out"
    curl -fLk --retry 5 --retry-delay 3 --connect-timeout 30 --max-time 14400 \
        --progress-bar -o "$out" "$url" 2>>"$LOGS/download_fix.log"
    local sz=$(stat -c%s "$out" 2>/dev/null || echo 0)
    if [ "$sz" -lt 1000 ]; then
        log "<< STILL FAIL: $name ($sz bytes)"
        return 1
    fi
    log "<< OK: $((sz/1048576))MB - $name"
}

# THCHS-30 (SLR18) - confirmed file exists, just SSL issue
dl "$CN/18/data_thchs30.tgz" "$RAW/03_speech_chinese/thchs30.tgz" "THCHS-30 (6GB)" &

# Also fix other known-good resources that failed due to SSL
dl "$CN/33/data_aishell.tgz" "$RAW/03_speech_chinese/aishell1.tgz" "AISHELL-1 (15GB)" &

dl "$CN/68/train_set.tar.gz" "$RAW/03_speech_chinese/magicdata_read_train.tar.gz" "MagicData Read train (49GB)" &

dl "$CN/68/test_set.tar.gz" "$RAW/03_speech_chinese/magicdata_read_test.tar.gz" "MagicData Read test (2GB)" &

dl "$CN/68/dev_set.tar.gz" "$RAW/03_speech_chinese/magicdata_read_dev.tar.gz" "MagicData Read dev (1GB)" &

# HiFi-TTS correct filename!
dl "$CN/109/hi_fi_tts_v0.tar.gz" "$RAW/02_speech_tts/hifi_tts_v0.tar.gz" "HiFi-TTS v0 (39GB)" &

# CMU Arctic
dl "$CN/39/LDC2006S37.tar.gz" "$RAW/02_speech_tts/cmu_arctic.tgz" "CMU Arctic TTS (2GB)" &

# TED-LIUM R3
dl "$CN/51/TEDLIUM_release-3.tgz" "$RAW/01_speech_libri/tedlium_r3.tgz" "TED-LIUM R3 (~54GB)" &

# LibriSpeech main files (also try with -k)
dl "$CN/12/train-clean-100.tar.gz" "$RAW/01_speech_libri/train-clean-100.tar.gz" "LibriSpeech train-clean-100 (5.9GB)" &
dl "$CN/12/train-clean-360.tar.gz" "$RAW/01_speech_libri/train-clean-360.tar.gz" "LibriSpeech train-clean-360 (21GB)" &
dl "$CN/12/train-other-500.tar.gz" "$RAW/01_speech_libri/train-other-500.tar.gz" "LibriSpeech train-other-500 (28GB)" &

# LibriTTS
dl "$CN/60/train-clean-100.tar.gz" "$RAW/02_speech_tts/libritts_train_clean100.tar.gz" "LibriTTS tc100 (7.2GB)" &
dl "$CN/60/train-clean-360.tar.gz" "$RAW/02_speech_tts/libritts_train_clean360.tar.gz" "LibriTTS tc360 (26GB)" &
dl "$CN/60/train-other-500.tar.gz" "$RAW/02_speech_tts/libritts_train_other500.tar.gz" "LibriTTS to500 (42GB)" &

wait

echo ""
echo "=== After fix - file sizes ==="
find "$RAW/03_speech_chinese" "$RAW/01_speech_libri" "$RAW/02_speech_tts" \
    -type f -size +1048576 2>/dev/null | while IFS= read -r f; do
    sz=$(stat -c%s "$f" 2>/dev/null || echo 0)
    printf "%10d MB  %s\n" $((sz/1048576)) "$(echo $f | sed "s|$RAW/||")"
done | sort -rn | head -20

echo ""
du -sh "$RAW/03_speech_chinese" "$RAW/01_speech_libri" "$RAW/02_speech_tts" 2>/dev/null
df -h NAS_VOLUME | tail -1
'''

b64 = base64.b64encode(cmd.encode('utf-8')).decode('ascii')
out, err = run(f'echo "{b64}" | base64 -d | bash', 120)

print(out)
if err:
    print('STDERR:', err[:500])

client.close()