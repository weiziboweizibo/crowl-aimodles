import paramiko
import base64, time

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=60):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

DD = 'NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts'

SCRIPT = r'''
SD=$(find NAS_VOLUME -name "00_setup_nas.sh" -type f 2>/dev/null | head -1 | xargs dirname 2>/dev/null)
DD=$(dirname "$SD")
RAW="$DD/raw"
LOGS="$DD/logs"
ARIA2='NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c'
LIBDIR='NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib'

pkill -9 -f 'aria2c.*-d' 2>/dev/null | grep -v 7748 || true; sleep 3

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOGS/aria2_v8.log"; }
log "=== ARIA2C v8 - DIRECT URLS (bypass broken OpenSLR CN mirror) ==="

AOPTS="--check-certificate=false --max-tries=10 --retry-wait=5 --timeout=600 --connect-timeout=30 --max-concurrent-downloads=6 --split=4 --min-split-size=4M --max-connection-per-server=4 --auto-file-renaming=false --allow-overwrite=true"

adl() {
    local url="$1" dir="$2" out="$3" name="${4:-$out}"
    log ">> $name"
    mkdir -p "$dir"
    if [ -f "$dir/$out" ] && [ $(stat -c%s "$dir/$out" 2>/dev/null || echo 0) -gt 10485760 ]; then
        local sz=$(du -sh "$dir/$out" | awk '{print $1}')
        log "   SKIP exists ($sz)"
        return
    fi
    env LD_LIBRARY_PATH="$LIBDIR" nohup $ARIA2 $AOPTS \
        -d "$dir" -o "$out" "$url" >> "$LOGS/aria2_v8.log" 2>&1 &
}

# ============================================================
# SOURCE URLS - Direct downloads (NOT through broken OpenSLR CN)
# ============================================================

HF="https://hf-mirror.com/datasets"
HFORG="https://huggingface.co/datasets"
OSLR="https://openslr.org/resources"  # Main OpenSLR (not CN mirror!)
WIKI="https://dumps.wikimedia.org"

log "[G1] === AUDIO DATASETS (from HuggingFace mirrors + direct) ==="

# --- LibriSpeech (ASR corpus, ~30GB total) ---
adl "${HF}/k2-fsa/LibriSpeech/resolve/main/train-clean-100.tar.gz"   "$RAW/phase_a_audio" "ls_train-clean-100.tar.gz"     "LibriSpeech tc100 (6GB)"
adl "${HF}/k2-fsa/LibriSpeech/resolve/main/train-clean-360.tar.gz"   "$RAW/phase_a_audio" "ls_train-clean-360.tar.gz"     "LibriSpeech clean360 (23GB)"
adl "${HF}/k2-fsa/LibriSpeech/resolve/main/train-other-500.tar.gz"    "$RAW/phase_a_audio" "ls_train-other-500.tar.gz"      "LibriSpeech other500 (30GB)"
adl "${HF}/k2-fsa/LibriSpeech/resolve/main/dev-clean.tar.gz"          "$RAW/phase_a_audio" "ls_dev-clean.tar.gz"            "LS dev-clean (340MB)"
adl "${HF}/k2-fsa/LibriSpeech/resolve/main/dev-other.tar.gz"          "$RAW/phase_a_audio" "ls_dev-other.tar.gz"            "LS dev-other (270MB)"
adl "${HF}/k2-fsa/LibriSpeech/resolve/main/test-clean.tar.gz"         "$RAW/phase_a_audio" "ls_test-clean.tar.gz"           "LS test-clean (350MB)"
adl "${HF}/k2-fsa/LibriSpeech/resolve/main/test-other.tar.gz"         "$RAW/phase_a_audio" "ls_test-other.tar.gz"           "LS test-other (240MB)"

# --- LibriTTS (TTS corpus, ~80GB total) ---
adl "${HF}/polyAI/libritts_tts/resolve/main/train-clean-100.tar.gz"  "$RAW/phase_a_audio" "lt_train-clean-100.tar.gz"     "LibriTTS tc100 (7GB)"
adl "${HF}/polyAI/libritts_tts/resolve/main/train-clean-360.tar.gz"  "$RAW/phase_a_audio" "lt_train-clean-360.tar.gz"     "LibriTTS clean360 (26GB)"
adl "${HF}/polyAI/libritts_tts/resolve/main/train-other-500.tar.gz"   "$RAW/phase_a_audio" "lt_train-other-500.tar.gz"      "LibriTTS other500 (42GB)"
adl "${HF}/polyAI/libritts_tts/resolve/main/dev-clean.tar.gz"         "$RAW/phase_a_audio" "lt_dev-clean.tar.gz"            "LT dev-clean (570MB)"
adl "${HF}/polyAI/libritts_tts/resolve/main/dev-other.tar.gz"         "$RAW/phase_a_audio" "lt_dev-other.tar.gz"            "LT dev-other (550MB)"
adl "${HF}/polyAI/libritts_tts/resolve/main/test-clean.tar.gz"        "$RAW/phase_a_audio" "lt_test-clean.tar.gz"           "LT test-clean (720MB)"
adl "${HF}/polyAI/libritts_tts/resolve/main/test-other.tar.gz"        "$RAW/phase_a_audio" "lt_test-other.tar.gz"           "LT test-other (530MB)"

# --- HiFi-TTS (39GB!) ---
adl "${HF}/m-speech/hifi_tts/resolve/main/VCTK-Corpus.tar.gz"         "$RAW/phase_a_audio" "hifi_vctk.tar.gz"              "HiFi VCTK (11GB)"
adl "${HF}/m-speech/hifi_tts/resolve/main/LJSpeech.zip"               "$RAW/phase_a_audio" "hifi_ljspeech.zip"             "HiFi LJSpeech (2.6GB)"
adl "${HF}/m-speech/hifi_tts/resolve/main/multispider.zip"            "$RAW/phase_a_audio" "hifi_multispider.zip"          "HiFi MultiSpider (5GB)"
adl "${HF}/m-speech/hifi_tts/resolve/main/arctic-02017-hifi_tts.zip" "$RAW/phase_a_audio" "hifi_arctic.zip"               "HiFi Arctic (2.4GB)"
adl "${HF}/m-speech/hifi_tts/resolve/main/extra_speech.zip"           "$RAW/phase_a_audio" "hifi_extra_speech.zip"          "HiFi Extra (10GB)"
adl "${HF}/m-speech/hifi_tts/resolve/main/prosody_augmentation.tar.gz" "$RAW/phase_a_audio" "hifi_prosody.tgz"              "HiFi Prosody (8GB)"

# --- AISHELL Series (Chinese speech) ---
adl "${HF}/cosing/AISHELL-1/resolve/main/data_aishell.tgz"            "$RAW/phase_a_audio" "aishell1.tgz"                   "AISHELL-1 (15GB)"
adl "${HF}/cosing/aishell3/resolve/main/data_aishell3.tgz"            "$RAW/phase_a_audio" "aishell3.tgz"                   "AISHELL-3 (18GB)"
adl "${HF}/cosing/AISHELL-4/resolve/main/train_L.tar.gz"              "$RAW/phase_a_audio" "aishell4_train_L.tar.gz"         "AISHELL-4 L (24GB)"
adl "${HF}/cosing/AISHELL-4/resolve/main/train_M.tar.gz"              "$RAW/phase_a_audio" "aishell4_train_M.tar.gz"         "AISHELL-4 M (7GB)"
adl "${HF}/cosing/AISHELL-4/resolve/main/train_S.tar.gz"              "$RAW/phase_a_audio" "aishell4_train_S.tar.gz"         "AISHELL-4 S (13GB)"
adl "${HF}/cosing/AISHELL-4/resolve/main/test.tar.gz"                 "$RAW/phase_a_audio" "aishell4_test.tar.gz"            "AISHELL-4 test (5GB)"

# --- MagicData Read Speech (49GB) ---
adl "${HF}/MagicHub/data_read Speech/resolve/main/train_set.tar.gz"   "$RAW/phase_a_audio" "magicdata_train.tar.gz"          "MagicData train (49GB)" 2>/dev/null || \
adl "${OSLR}/68/train_set.tar.gz"                                      "$RAW/phase_a_audio" "magicdata_train_oslr.tar.gz"     "MagicData train OSLR (49GB)"

# --- THCHS-30 (Chinese ASR, 6GB) ---
adl "${HF}/openslr/openslr_dev_00018/resolve/main/data_thchs30.tgz"    "$RAW/phase_a_audio" "thchs30.tgz"                    "THCHS-30 (6GB)"

# --- Free ST Chinese (7.7GB) ---
adl "${OSLR}/38/ST-CMDS-20170001_1-OS.tar.gz"                          "$RAW/phase_a_audio" "freest_chinese.tar.gz"           "FreeST Chinese (7.7GB)"

# --- Primewords Chinese (8.4GB) ---
adl "${OSLR}/47/primewords_md_2018_set1.tar.gz"                        "$RAW/phase_a_audio" "primewords_chinese.tar.gz"       "Primewords (8.4GB)"

# --- Korean Zeroth (9.6GB) ---
adl "${OSLR}/40/zeroth_korean.tar.gz"                                   "$RAW/phase_a_audio" "korean_zeroth.tar.gz"            "Korean Zeroth (9.6GB)"

# --- RuLS Russian (8.5GB) ---
adl "${OSLR}/96/ruls_data.tar.gz"                                       "$RAW/phase_a_audio" "ruls_russian.tar.gz"              "RuLS (8.5GB)"

# --- German TTS Thorsten (2.8GB) ---
adl "${OSLR}/95/thorsten-de_v02.tgz"                                    "$RAW/phase_a_audio" "thorsten_de.tgz"                 "German TTS (2.8GB)"

# --- CMU Arctic (2GB) ---
adl "${OSLR}/39/LDC2006S37.tar.gz"                                      "$RAW/phase_a_audio" "cmu_arctic.tgz"                  "CMU Arctic (2GB)"

# --- Seoul Corpus (2.4GB) ---
adl "${OSLR}/113/sound.tgz"                                             "$RAW/phase_a_audio" "seoul_corpus_sound.tgz"          "Seoul Corpus (2.4GB)"

# --- TEDx Spanish (2.2GB) ---
adl "${OSLR}/67/tedx_spanish_corpus.tgz"                                "$RAW/phase_a_audio" "tedx_spanish.tar.gz"             "TEDx Spanish (2.2GB)"

# --- MUSAN noise (10GB) ---
adl "${HF}/speechbrain/musan/resolve/main/musan.tar.gz"                "$RAW/phase_a_audio" "musan.tar.gz"                    "MUSAN (10GB)"

# --- RWCP Sound Scene (1.4GB) ---
adl "${OSLR}/13/RWCP.tar.gz"                                            "$RAW/phase_a_audio" "RWCP_sound_scene.tar.gz"         "RWCP (1.4GB)"

# --- Mobvoi Hotwords (17GB) ---
adl "${OSLR}/87/mobvoi_hotword_dataset.tgz"                             "$RAW/phase_a_audio" "mobvoi_hotwords.tgz"            "Mobvoi (17GB)"

# --- CN-Celeb (21GB) ---
adl "${OSLR}/82/cn-celeb_v2.tar.gz"                                     "$RAW/phase_a_audio" "cn_celeb_v2.tar.gz"              "CN-Celeb (21GB)"

# --- Golos Russian (17GB + 4.4GB model) ---
adl "${OSLR}/114/golos_opus.tar.gz"                                     "$RAW/phase_a_audio" "golos_opus.tar.gz"               "Golos (17GB)"
adl "${OSLR}/114/kenlms.tar.gz"                                         "$RAW/phase_a_audio" "golos_kenlms.tar.gz"             "Golos kenlms (4.4GB)"

# --- MediaSpeech multilingual ---
adl "${OSLR}/108/AR.tgz" "$RAW/phase_a_audio" "mediaspeech_AR.tgz" "MediaSpeech AR"
adl "${OSLR}/108/ES.tgz" "$RAW/phase_a_audio" "mediaspeech_ES.tgz" "MediaSpeech ES"
adl "${OSLR}/108/FR.tgz" "$RAW/phase_a_audio" "mediaspeech_FR.tgz" "MediaSpeech FR"
adl "${OSLR}/108/TR.tgz" "$RAW/phase_a_audio" "mediaspeech_TR.tgz" "MediaSpeech TR"

# --- Deeply Korean ---
adl "${OSLR}/97/KoreanReadSpeechCorpus.tar.gz"                          "$RAW/phase_a_audio" "deeply_korean.tar.gz"            "Deeply Korean"

# --- Pansori TEDxKR ---
adl "${OSLR}/58/pansori-tedxkr-corpus-1.0.tar.gz"                      "$RAW/phase_a_audio" "pansori_tedxkr.tar.gz"           "Pansori TEDxKR"

# --- VoxForge Javanese (16 parts, ~17GB) ---
for c in 0 1 2 3 4 5 6 7 8 9 a b c d e f; do
    adl "${OSLR}/35/asr_javanese_${c}.zip" "$RAW/phase_a_audio/voxforge" "jav_${c}.zip" "Jav ${c}"
done

# --- M-AILABS Bengali (16 parts, ~14GB) ---
for c in 0 1 2 3 4 5 6 7 8 9 a b c d e f; do
    adl "${OSLR}/53/asr_bengali_${c}.zip"   "$RAW/phase_a_audio/bengali" "ben_${c}.zip" "Ben ${c}"
done

# --- EmoV-DB (emotion speech) ---
for f in bea_Angry bea_Neutral sam_Angry sam_Neutral jenie_Angry bea_Sleepy sam_Amused bea_Disgusted; do
    adl "${OSLR}/115/${f}.tar.gz" "$RAW/phase_a_audio/emov" "${f}.tar.gz" "EmoV ${f}"
done

# --- ESC-50 environmental sounds ---
adl "https://github.com/karoldvl/ESC-50/archive/master.zip"             "$RAW/phase_a_audio" "esc50.zip"                     "ESC-50 Audio"

wait; log "[G1] ALL audio launched ($(date +%H:%M:%S))"

# ============================================================
# G2: WIKIPEDIA DUMPS (sequential to avoid 429)
# ============================================================
log "[G2] === WIKIPEDIA (sequential with delay) ==="
AOPTS_WIKI="--check-certificate=false --max-tries=10 --retry-wait=10 --timeout=900 --connect-timeout=30 -s 1 --max-concurrent-downloads=1 --auto-file-renaming=false --allow-overwrite=true"

BIG_WIKIS="en de fr es ja ru pt it ar hi ko zh vi th id sv cs pl tr uk he fa bn te nl eu el hu ka ms sw ca no fi da ro bg hr sk lt sl sr lv et af"
SMALL_WIKIS="is hy my ne pa ur az bs gl kk ky mn sq ta uz"

for lang in $BIG_WIKIS $SMALL_WIKIS; do
    wf="$RAW/phase_b_text/wiki_${lang}.xml.bz2"
    if [ -f "$wf" ] && [ $(stat -c%s "$wf" 2>/dev/null || echo 0) -gt 10485760 ]; then
        continue
    fi
    log ">> [Wiki] $lang"
    env LD_LIBRARY_PATH="$LIBDIR" $ARIA2 $AOPTS_WIKI \
        -d "$RAW/phase_b_text" -o "wiki_${lang}.xml.bz2" \
        "${WIKI}/${lang}wiki/latest/${lang}wiki-latest-pages-articles.xml.bz2" \
        >> "$LOGS/aria2_v8_wiki.log" 2>&1
    log "<< [Wiki] $lang done ($(( $(stat -c%s "$wf" 2>/dev/null || echo 0) / 1048576 )) MB)"
    sleep 3
done
log "[G2] Wikipedia complete ($(date +%H:%M:%S))"

# ============================================================
# G3: CODE / SOFTWARE (fast CDNs with split support)
# ============================================================
log "[G3] === CODE/SOFTWARE (split=8 for fast CDNs) ==="
AOPTS_FAST="--check-certificate=false --max-tries=5 --retry-wait=3 --timeout=300 --connect-timeout=15 --split=8 --min-split-size=2M --max-connection-per-server=8 --auto-file-renaming=false --allow-overwrite=true"

adl_fast() {
    local url="$1" dir="$2" out="$3" name="${4:-$out}"
    log ">> [FAST] $name"
    mkdir -p "$dir"
    if [ -f "$dir/$out" ] && [ $(stat -c%s "$dir/$out" 2>/dev/null || echo 0) -gt 1048576 ]; then
        log "   SKIP ($(du -sh "$dir/$out" | awk '{print $1}'))"
        return
    fi
    env LD_LIBRARY_PATH="$LIBDIR" nohup $ARIA2 $AOPTS_FAST \
        -d "$dir" -o "$out" "$url" >> "$LOGS/aria2_v8_fast.log" 2>&1 &
}

# Google CDN (supports range requests well)
adl_fast "https://dl.google.com/android/studio/install/2024.2.1.11/android-studio-2024.2.1.11-windows.exe" "$RAW/phase_c_code" "android_studio.exe" "Android Studio (1.2G)"
adl_fast "https://releases.ubuntu.com/24.04/ubuntu-24.04-desktop-amd64.iso" "$RAW/phase_c_code" "ubuntu_24.04.iso" "Ubuntu ISO (4.7G)"
adl_fast "https://go.dev/dl/go1.22.0.linux-arm64.tar.gz" "$RAW/phase_c_code" "go1.22.linux-arm64.tar.gz" "Go ARM64"
adl_fast "https://cdn.azul.com/zulu/bin/zulu17.48.15-ca-jdk17.0.13-linux_aarch64.tar.gz" "$RAW/phase_c_code" "zulu_jdk17_arm64.tar.gz" "Zulu JDK17"

# Apache / Node.js / Python / Rust
adl_fast "https://archive.apache.org/dist/spark/spark-3.5.3-bin-hadoop3.tgz" "$RAW/phase_c_code" "spark-3.5.3.tgz" "Apache Spark"
adl_fast "https://nodejs.org/dist/v20.11.0/node-v20.11.0-linux-arm64.tar.xz" "$RAW/phase_c_code" "node-v20.linux-arm64.tar.xz" "Node.js 20"
adl_fast "https://www.python.org/ftp/python/3.12.2/Python-3.12.2.tgz" "$RAW/phase_c_code" "Python-3.12.2.tgz" "Python Src"
adl_fast "https://static.rust-lang.org/rustup/dist/aarch64-unknown-linux-gnu/rustup-init" "$RAW/phase_c_code" "rustup-init-aarch64" "Rust Init"

# Miniforge / Debian / Fedora / OpenJDK
adl_fast "https://github.com/conda-forge/miniforge/releases/download/24.9.2-0/Miniforge3-Linux-aarch64.sh" "$RAW/phase_c_code" "miniforge_arm64.sh" "Miniforge"
adl_fast "https://cdimage.debian.org/debian-cd/current/arm64/iso-cd/debian-12.7.0-arm64-netinst.iso" "$RAW/phase_c_code" "debian12_arm64_netinst.iso" "Debian ARM64"
adl_fast "https://download.fedoraproject.org/pub/fedora/linux/releases/41/Everything/aarch64/iso/Fedora-Workstation-netinst-aarch64-41-1.14.iso" "$RAW/phase_c_code" "fedora41_workstation.iso" "Fedora41"
adl_fast "https://download.java.net/java/GA/jdk21.0.6/fc1197c228744e71b3bb50d7af426ea5/7/GPL/openjdk-21.0.6_linux-aarch64_bin.tar.gz" "$RAW/phase_c_code" "openjdk21_linux_aarch64.tar.gz" "OpenJDK21"

wait; log "[G3] Fast CDN launched ($(date +%H:%M:%S))"

# ============================================================
# G4: DIALECTS (from HuggingFace China mirror)
# ============================================================
log "[G4] === DIALECTS (hf-mirror.com) ==="
adl "${HF}/CZLC/CantoneseASR/resolve/mainDATA_ROOT/train.tar.gz"       "$RAW/phase_d_dialect" "cantonese_asr.tar.gz"       "Cantonese ASR"
adl "${HF}/Common-Voice/common_voice_zh_HK/resolve/main/train.parquet" "$RAW/phase_d_dialect" "commonvoice_hk.parquet"     "CV HK"
adl "${HF}/ASLP-lab/WenetSpeech-Chuan/resolve/mainDATA_ROOT/train.tar.gz" "$RAW/phase_d_dialect" "wenetspeech_chuan.tar.gz"    "Wenet Chuan"
adl "${HF}/Common-Voice/common_voice_zh_TW/resolve/main/train.parquet" "$RAW/phase_d_dialect" "commonvoice_tw.parquet"     "CV TW"
adl "${HF}/google/fleurs/resolve/mainDATA_ROOT/zh_CN/train.parquet"      "$RAW/phase_d_dialect" "fleurs_zhcn.parquet"         "FLEURS ZH"
adl "${HF}/google/fleurs/resolve/mainDATA_ROOT/zh_HK/train.parquet"      "$RAW/phase_d_dialect" "fleurs_zhhk.parquet"         "FLEURS HK"
adl "${HF}/google/fleurs/resolve/mainDATA_ROOT/zh_TW/train.parquet"      "$RAW/phase_d_dialect" "fleurs_zhtw.parquet"         "FLEURS TW"
adl "${HF}/google/fleurs/resolve/mainDATA_ROOT/yue_Hant/train.parquet"   "$RAW/phase_d_dialect" "fleurs_yue.parquet"           "FLEURS Yue"

wait; log "[G4] Dialects launched ($(date +%H:%M:%S))"

sleep 20

echo ""
echo "========== FINAL STATUS =========="
echo "aria2c procs: $(ps aux | grep 'aria2c.*-d' | grep -v grep | wc -l)"
TOTAL=0; fc=0
for f in $(find "$RAW" -type f 2>/dev/null); do sz=$(stat -c%s "$f" 2>/dev/null||echo 0); TOTAL=$((TOTAL+sz)); fc=$((fc+1)); done
echo "Total downloaded: $((TOTAL/1048576)) MB ($((TOTAL/1073741824)) GB) in $fc files"
du -sh "$RAW"/phase_* 2>/dev/null
df -h NAS_VOLUME | tail -1
log "=== V8 COMPLETE ==="
'''

b64_script = base64.b64encode(SCRIPT.encode('utf-8')).decode('ascii')

print("[1/3] Uploading v8 script to NAS...")
run(f'mkdir -p "{DD}/logs"')
out, err = run(f'echo "{b64_script}" | base64 -d > "{DD}/download_v8_direct.sh" && chmod +x "{DD}/download_v8_direct.sh" && echo OK')
print(f"Upload: {out}")

print("\n[2/3] Killing stalled processes & launching v8...")
run(f'pkill -9 -f "aria2c.*-d" 2>/dev/null; sleep 2')
out, err = run(f'nohup bash "{DD}/download_v8_direct.sh" > "{DD}/logs/v8_launch.log" 2>&1 & echo PID=$!')
print(f"Launch: {out}")

time.sleep(8)

print("\n[3/3] Verifying...")
out, err = run(f'''
echo "--- Aria2c processes ---"
ps aux | grep aria2c | grep -v grep | wc -l
echo "--- Active connections ---"
ss -tnp 2>/dev/null | grep aria2c | wc -l || echo "0"
echo "--- Recent log ---"
tail -25 "{DD}/logs/aria2_v8.log" 2>/dev/null || echo "(no log yet)"
echo "--- Disk ---"
df -h NAS_VOLUME | tail -1
''')
print(out)

client.close()
print("\nDone! V8 direct-URL download manager running on NAS.")
