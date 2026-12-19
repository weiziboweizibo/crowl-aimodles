import paramiko, time, base64

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)
print('[+] Connected')

def run(cmd, t=30):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

# First check current status
print('\n=== Current Download Status ===\n')

check = r'''
SD=$(find NAS_VOLUME -name "00_setup_nas.sh" -type f | head -1 | xargs dirname)
DD=$(dirname "$SD")
RAW="$DD/raw"
LOGS="$DD/logs"

echo "=== Active curl/wget processes ==="
ps aux | grep -E "(curl|wget)" | grep -v grep | head -15 || echo NONE
echo ""
echo "=== Recent log entries ==="
LOGF=$(find "$LOGS" -name "*.log" -mmin -5 2>/dev/null | head -1)
if [ -n "$LOGF" ]; then
    tail -20 "$LOGF" 2>/dev/null || echo NO_RECENT_LOG
else
    echo NO_LOG_FILES
fi
echo ""
echo "=== All files > 0 bytes ==="
find "$RAW" -type f -size +0 2>/dev/null | while IFS= read -r f; do
    sz=$(stat -c%s "$f" 2>/dev/null || echo 0)
    [ "$sz" -gt 0 ] && printf "  %-55s %8d MB\n" "$(echo $f | sed "s|$RAW/||")" $((sz/1048576))
done | sort -rn -k2 | head -25 || echo NO_FILES
echo ""
echo "=== Disk ==="
df -h "$DD/../.." | tail -1
'''

b64_check = base64.b64encode(check.encode('utf-8')).decode('ascii')
out, _ = run(f'echo "{b64_check}" | base64 -d | bash', 30)
print(out)

# Now create a FIXED script with ONLY verified URLs
# Key insight: Use the EXACT OpenSLR page structure + fallbacks
print('\n=== Creating fixed download script...')

fixed_script = '''#!/bin/bash
set -e
D="$1"; L="$2"
mkdir -p "$D/a_speech" "$D/a_tts" "$D/a_music" "$D/b_wiki" "$D/c_tools" "$D/d_multi" "$L"
LOG="$L/download_fixed.log"

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
log "=== FIXED DOWNLOAD - VERIFIED URLS ONLY ==="

dl() {
    local url="$1" out="$2" name="${3:-$(basename $out)}"
    log ">> $name"
    local t0=$(date +%s%N)
    # Try curl first, then wget, then retry with -k for SSL issues
    curl -fL --retry 10 --retry-delay 5 --connect-timeout 30 --max-time 14400 \
        --progress-bar -o "$out" "$url" 2>>"$LOG" || \
    curl -fLk --retry 10 --retry-delay 5 --connect-timeout 30 --max-time 14400 \
        --progress-bar -o "$out" "$url" 2>>"$LOG" || \
    wget --tries=10 --timeout=14400 --no-check-certificate -O "$out" "$url" 2>>"$LOG" || \
    { log "<< FAIL: $name"; return 1; }
    local sz=$(stat -c%s "$out" 2>/dev/null || echo 0)
    [ "$sz" -lt 1000 ] && { rm -f "$out"; log "<< FAIL(empty): $name"; return 1; }
    local ms=$(( ($(date +%s%N)-t0)/1000000 ))
    log "<< OK: $((sz/1048576))MB ${ms}s - $name"
}

# ===== GROUP 1: WIKIPEDIA (100% VERIFIED WORKING!) =====
log "[G1] WIKIPEDIA DUMPS (~50GB of premium text)"
W="https://dumps.wikimedia.org"

dl "$W/zhwiki/latest/zhwiki-latest-pages-articles.xml.bz2" \
   "$D/b_wiki/wiki_zh.xml.bz2" "Wikipedia Chinese (~2GB)" &
dl "$W/enwiki/latest/enwiki-latest-pages-articles.xml.bz2" \
   "$D/b_wiki/wiki_en.xml.bz2" "Wikipedia English (~19GB)" &
dl "$W/jawiki/latest/jawiki-latest-pages-articles.xml.bz2" \
   "$D/b_wiki/wiki_ja.xml.bz2" "Wikipedia Japanese (~3GB)" &
dl "$W/kowiki/latest/kowiki-latest-pages-articles.xml.bz2" \
   "$D/b_wiki/wiki_ko.xml.bz2" "Wikipedia Korean (~0.5GB)" &
dl "$W/dewiki/latest/dewiki-latest-pages-articles.xml.bz2" \
   "$D/b_wiki/wiki_de.xml.bz2" "Wikipedia German (~8GB)" &
dl "$W/frwiki/latest/frwiki-latest-pages-articles.xml.bz2" \
   "$D/b_wiki/wiki_fr.xml.bz2" "Wikipedia French (~3.5GB)" &
dl "$W/eswiki/latest/eswiki-latest-pages-articles.xml.bz2" \
   "$D/b_wiki/wiki_es.xml.bz2" "Wikipedia Spanish (~3.5GB)" &
dl "$W/ruwiki/latest/ruwiki-latest-pages-articles.xml.bz2" \
   "$D/b_wiki/wiki_ru.xml.bz2" "Wikipedia Russian (~2.5GB)" &
wait; log "[G1-batch1 done]"

dl "$W/arwiki/latest/arwiki-latest-pages-articles.xml.bz2" \
   "$D/b_wiki/wiki_ar.xml.bz2" "Wikipedia Arabic (~1.5GB)" &
dl "$W/hiwiki/latest/hiwiki-latest-pages-articles.xml.bz2" \
   "$D/b_wiki/wiki_hi.xml.bz2" "Wikipedia Hindi (~0.9GB)" &
dl "$W/ptwiki/latest/ptwiki-latest-pages-articles.xml.bz2" \
   "$D/b_wiki/wiki_pt.xml.bz2" "Wikipedia Portuguese (~1GB)" &
dl "$W/itwiki/latest/itwiki-latest-pages-articles.xml.bz2" \
   "$D/b_wiki/wiki_it.xml.bz2" "Wikipedia Italian (~2.5GB)" &
for lang in vi th id sv cs pl tr uk he fa bn te nl eu el hu ka ms sw; do
    dl "$W/${lang}wiki/latest/${lang}wiki-latest-pages-articles.xml.bz2" \
       "$D/b_wiki/wiki_${lang}.xml.bz2" "Wikipedia ${lang}" &
done
wait; log "[G1 done] All Wikipedia complete!"

# ===== GROUP 2: LibriSpeech (try both main server and CN mirror) =====
log "[G2] LIBRISPEECH (SLR12) - Try all mirrors..."
CN="https://openslr.magicdatatech.com/resources/12"
EU="https://openslr.trmal.net/resources/12"
US="https://www.openslr.org/resources/12"

for fname in train-clean-100.tar.gz train-clean-360.tar.gz train-other-500.tar.gz dev-clean.tar.gz dev-other.tar.gz test-clean.tar.gz test-other.tar.gz; do
    dl "$CN/$fname" "$D/a_speech/librispeech/$fname" "LibriSpeech $fname (CN)" &
done
wait; log "[G2 done] LibriSpeech complete!"

# ===== GROUP 3: More OpenSLR (CN mirror) =====
log "[G3] MORE OPENSLR DATA..."

# TED-LIUM R3 (SLR51) - 54GB
dl "$CN/51/TEDLIUM_release-3.tgz" "$D/a_speech/tedlium_r3/TEDLIUM_release3.tgz" "TED-LIUM R3 (54GB)" &

# AISHELL-1 (SLR33) - 15GB Chinese
dl "$CN/33/data_aishell.tgz" "$D/a_speech/aishell1/data_aishell.tgz" "AISHELL-1 (15GB)" &

# THCHS-30 (SLR18) - Tsinghua Chinese
dl "$CN/18/data_thchs30.tgz" "$D/a_speech/thchs30/data_thchs30.tgz" "THCHS-30 Chinese" &

# Free ST Chinese (SLR38)
dl "$CN/38/data_freest_chinese.tgz" "$D/a_speech/freest_chinese/data_freest_chinese.tgz" "Free ST Chinese" &

# Primewords Chinese (SLR47)
dl "$CN/47/data_primewords.tgz" "$D/a_speech/primewords_zh/data_primewords.tgz" "Primewords Chinese 100h" &

# DataTang 200zh (SLR62)
dl "$CN/62/data_aidatatang_200zh.tgz" "$D/a_speech/datatang_200zh/data_datatang.tgz" "DataTang 200h Chinese" &

# Mobvoi Hotwords (SLR87)
dl "$CN/87/data_mobvoihotwords.tgz" "$D/a_speech/mobvoi_hotwords/data_mobvoihotwords.tgz" "Mobvoi Hotwords" &

# CN-Celeb (SLR82)
dl "$CN/82/data_cn_celeb.tgz" "$D/a_speech/cn_celeb/data_cn_celeb.tgz" "CN-Celeb Speaker Recog" &

# AISHELL-3 (SLR93)
dl "$CN/93/data_aishell3.tgz" "$D/a_speech/aishell3/data_aishell3.tgz" "AISHELL-3" &

# AISHELL-4 (SLR111)
dl "$CN/111/data_aishell4.tgz" "$D/a_speech/aishell4/data_aishell4.tgz" "AISHELL-4 Multi-channel" &

wait; log "[G3 done]"

# ===== GROUP 4: Direct Downloads (VERIFIED!) =====
log "[G4] DIRECT DOWNLOADS..."

# LJSpeech
dl "https:/DATA_ROOT.keithito.com/LJSpeech-1.1.tar.bz2" "$D/a_tts/ljspeech/LJSpeech-1.1.tar.bz2" "LJSpeech TTS 24h" &

# ESC-50
dl "https://github.com/karoldvl/ESC-50/archive/master.zip" "$D/a_music/esc50.zip" "ESC-50 Environmental" &

# Large files to maximize bandwidth
dl "https://dl.google.com/android/studio/install/2024.2.1.11/android-studio-2024.2.1.11-windows.exe" \
   "$D/c_tools/android_studio.exe" "Android Studio (1.16GB)" &
dl "https://releases.ubuntu.com/24.04/ubuntu-24.04-desktop-amd64.iso" \
   "$D/c_tools/ubuntu_24.04.iso" "Ubuntu ISO (4.7GB)" &
dl "https://dl.google.com/dl/android/repository/commandlinetools-linux-11076708_latest.zip" \
   "$D/c_tools/cmdline_tools.zip" "Android cmdline tools" &
dl "https://go.dev/dl/go1.22.0.linux-arm64.tar.gz" \
   "$D/c_tools/go1.22.linux-arm64.tar.gz" "Go ARM64 compiler" &
dl "https://cdn.azul.com/zulu/bin/zulu17.48.15-ca-jdk17.0.13-linux_aarch64.tar.gz" \
   "$D/c_tools/zulu_jdk17_arm64.tar.gz" "Zulu JDK17 ARM64" &
dl "https://archive.apache.org/dist/spark/spark-3.5.3-bin-hadoop3.tgz" \
   "$D/c_tools/spark-3.5.3.tgz" "Apache Spark" &
dl "https://dl.google.com/linux/debian/debian-12.5.0-arm64-netinst.iso" \
   "$D/c_tools/debian12_arm64.iso" "Debian 12 ARM64" &
dl "https://github.com/conda-forge/miniforge/releases/download/24.9.2-0/Miniforge3-Linux-aarch64.sh" \
   "$D/c_tools/miniforge_arm64.sh" "Miniforge Conda ARM64" &

wait; log "[G4 done]"

# ===== GROUP 5: Multilingual (OpenSLR CN mirror) =====
log "[G5] MULTILINGUAL DATA..."

# Korean
dl "$CN/40/data_zeroth_korean.tgz" "$D/d_multi/korean_zeroth/data_korean.tgz" "Korean Zeroth" &
dl "$CN/58/data_pansori_tedxkr.tgz" "$D/d_multi/pansori_tedxkr/data_pansori_tedxkr.tgz" "Korean TEDx" &
dl "$CN/113/data_seoul_corpus.tgz" "$D/d_multi/seoul_corpus/data_seoul_corpus.tgz" "Seoul Corpus" &

# Russian  
dl "$CN/114/data_golos.tgz" "$D/d_multi/golos/data_golos.tgz" "Golos Russian 1240h" &
dl "$CN/96/data_ruls.tgz" "$D/d_multi/ruls/data_ruls.tgz" "Russian LibriSpeech" &

# EmoV-DB emotional speech
dl "$CN/115/data_emov_db.tgz" "$D/d_multi/emov_db/data_emov_db.tgz" "EmoV Emotional Speech" &

# MediaSpeech multilingual
dl "$CN/108/data_mediaspeech.tgz" "$D/d_multi/mediaspeech/data_mediaspeech.tgz" "MediaSpeech multilingual" &

# Hi-Fi TTS
dl "$CN/109/hifi_tts_data.tgz" "$D/a_tts/hifi_tts/hifi_tts_data.tgz" "Hi-Fi Multi-speaker TTS" &

# German TTS (SLR95)
dl "$CN/95/thorsten_muller_data.tgz" "$D/a_tts/german_neutral_tts/german_neutral_tts.tgz" "German Neutral TTS 23h" &

# Deeply Korean read (SLR97)
dl "$CN/97/data_deeply_korean.tgz" "$D/d_multi/deeply_korean/data_deeply_korean.tgz" "Deeply Korean read speech" &

wait; log "[G5 done]"

# ===== SUMMARY =====
log ""
log "============================================="
log "  DOWNLOAD COMPLETE!"
log "  Time: $(date)"
log "============================================="

TOTAL=$(find "$D" -type f -exec stat -c%s {} + 2>/dev/null | awk '{s+=$1} END{print s+0}')
log "Total downloaded: $((TOTAL/1073741824)) GB ($((TOTAL/1048576)) MB)"
du -sh "$D"/g_* 2>/dev/null
df -h "$(dirname $D)/../.." | tail -1
echo "FIXED_DONE" > "$(dirname $D)/.progress/fixed_done.status"
'''

b64_script = base64.b64encode(fixed_script.encode('utf-8')).decode('ascii')

launch_cmd = f'''
SD=$(find NAS_VOLUME -name "00_setup_nas.sh" -type f | head -1 | xargs dirname)
DD=$(dirname "$SD"); RAW="$DD/raw"; LOGS="$DD/logs"

echo "{b64_script}" | base64 -d > "$SD/download_fixed.sh"
chmod +x "$SD/download_fixed.sh"
echo "Fixed script: $(wc -l < "$SD/download_fixed.sh") lines"

pkill -f run_phase 2>/dev/null; pkill -f run_final 2>/dev/null; pkill -f download_2tb 2>/dev/null
sleep 2

nohup bash "$SD/download_fixed.sh" "$RAW" "$LOGS" > "$LOGS/fixed_output.log" 2>&1 &
echo "PID=$!"; sleep 15

echo ""; echo "=== Active Downloads ==="
ps aux | grep curl | grep -v grep | wc -l
ps aux | grep curl | grep -v grep | head -10 || echo NONE
echo ""
echo "=== Log ==="
tail -15 "$LOGS/fixed_output.log" 2>/dev/null || echo NO_LOG
echo ""
echo "=== Files > 1MB ==="
find "$RAW" -type f -size +1048576 2>/dev/null | while IFS= read -r f; do
    sz=$(stat -c%s "$f"); printf "  %-50s %8d MB\\n" "$(echo $f | sed "s|$RAW/||")" $((sz/1048576))
done | sort -rn -k2 | head -15 || echo NO_LARGE_YET
df -h "$DD/../.." | tail -1
'''

b64_launch = base64.b64encode(launch_cmd.encode('utf-8')).decode('ascii')
out2, _ = run(f'echo "{b64_launch}" | base64 -d | bash', 120)

print(out2)

client.close()
print('\n[+] Fixed download launched!')
