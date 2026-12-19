import paramiko
import base64, time

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=60):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

# Step 1: Find working directory
out, err = run('find NAS_VOLUME -name "00_setup_nas.sh" -type f 2>/dev/null | head -1 | xargs dirname 2>/dev/null')
DD = out if out else 'NAS_VOLUME/科研素材/v42_infinite_dataset'
print(f"Working dir: {DD}")

# Step 2: Upload optimized script to NAS as a .sh file
SCRIPT = r'''
SD=$(find NAS_VOLUME -name "00_setup_nas.sh" -type f 2>/dev/null | head -1 | xargs dirname 2>/dev/null)
DD=$(dirname "$SD")
RAW="$DD/raw"
LOGS="$DD/logs"
ARIA2='NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c'
LIBDIR='NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib'
CN="https://openslr.magicdatatech.com/resources"
WIKI="https://dumps.wikimedia.org"

pkill -9 -f aria2c 2>/dev/null | grep -v 7748 || true; sleep 2

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOGS/aria2.log"; }
log "=== ARIA2C v7 OPTIMIZED (background) ==="

# Strategy:
# - OpenSLR: NO split (server returns 405), single connection + many parallel files
# - Wikipedia: sequential with delay to avoid 429
# - Google CDN/GitHub: use split=16 (they support range requests)

# ========== GROUP 1: OpenSLR (NO split, parallel files) ==========
log "[G1] OpenSLR - s=1, many files parallel"
AOPTS_1="--check-certificate=false --max-tries=5 --retry-wait=5 --timeout=600 --connect-timeout=30 -s 1 --max-concurrent-downloads=8 --auto-file-renaming=false --allow-overwrite=true"

adl1() {
    local url="$1" dir="$2" out="$3" name="${4:-$out}"
    log ">> [OSLR] $name"
    mkdir -p "$dir"
    if [ -f "$dir/$out" ] && [ $(stat -c%s "$dir/$out" 2>/dev/null || echo 0) -gt 1048576 ]; then
        log "   SKIP (exists: $(du -sh "$dir/$out" | awk '{print $1}'))"
        return
    fi
    env LD_LIBRARY_PATH="$LIBDIR" nohup $ARIA2 $AOPTS_1 \
        -d "$dir" -o "$out" "$url" >> "$LOGS/aria2_g1.log" 2>&1 &
}

# BIG files first (these take longest)
adl1 "$CN/109/hi_fi_tts_v0.tar.gz"          "$RAW/phase_a_audio" "hifi_tts_v0.tar.gz"              "HiFi-TTS (39G)" &
adl1 "$CN/68/train_set.tar.gz"            "$RAW/phase_a_audio" "magicdata_read_train.tar.gz"     "MagicData train (49G)" &
adl1 "$CN/12/train-other-500.tar.gz"      "$RAW/phase_a_audio" "train-other-500.tar.gz"        "LS other500 (28G)" &
adl1 "$CN/60/train-other-500.tar.gz"      "$RAW/phase_a_audio" "libritts_to500.tar.gz"           "LT other500 (42G)" &
adl1 "$CN/12/train-clean-360.tar.gz"     "$RAW/phase_a_audio" "train-clean-360.tar.gz"       "LS clean360 (21G)" &
adl1 "$CN/60/train-clean-360.tar.gz"      "$RAW/phase_a_audio" "libritts_clean360.tar.gz"        "LT clean360 (26G)" &
adl1 "$CN/82/cn-celeb_v2.tar.gz"           "$RAW/phase_a_audio" "cn_celeb_v2.tar.gz"              "CN-Celeb (21G)" &
adl1 "$CN/111/train_L.tar.gz"             "$RAW/phase_a_audio" "aishell4_train_L.tar.gz"         "AISHELL-4 L (24G)" &
adl1 "$CN/87/mobvoi_hotword_dataset.tgz"   "$RAW/phase_a_audio" "mobvoi_hotwords.tgz"            "Mobvoi (17G)" &
adl1 "$CN/114/golos_opus.tar.gz"           "$RAW/phase_a_audio" "golos_opus.tar.gz"               "Golos (17G)" &
adl1 "$CN/93/data_aishell3.tgz"            "$RAW/phase_a_audio" "aishell3.tgz"                    "AISHELL-3 (18G)" &
adl1 "$CN/33/data_aishell.tgz"             "$RAW/phase_a_audio" "aishell1.tgz"                    "AISHELL-1 (15G)" &
adl1 "$CN/17/musan.tar.gz"                 "$RAW/phase_a_audio" "musan.tar.gz"                     "MUSAN (10G)" &
adl1 "$CN/40/zeroth_korean.tar.gz"         "$RAW/phase_a_audio" "korean_zeroth.tar.gz"             "Korean Zeroth (9.6G)" &
adl1 "$CN/111/train_S.tar.gz"             "$RAW/phase_a_audio" "aishell4_train_S.tar.gz"         "AISHELL-4 S (13G)" &

# MEDIUM files
adl1 "$CN/47/primewords_md_2018_set1.tar.gz" "$RAW/phase_a_audio" "primewords_chinese.tar.gz"       "Primewords (8.4G)" &
adl1 "$CN/96/ruls_data.tar.gz"             "$RAW/phase_a_audio" "ruls_russian.tar.gz"              "RuLS (8.5G)" &
adl1 "$CN/38/ST-CMDS-20170001_1-OS.tar.gz"  "$RAW/phase_a_audio" "freest_chinese.tar.gz"            "Free ST (7.7G)" &
adl1 "$CN/114/kenlms.tar.gz"              "$RAW/phase_a_audio" "golos_kenlms.tar.gz"             "Golos kenlms (4.4G)" &
adl1 "$CN/111/train_M.tar.gz"             "$RAW/phase_a_audio" "aishell4_train_M.tar.gz"         "AISHELL-4 M (6.6G)" &
adl1 "$CN/12/train-clean-100.tar.gz"     "$RAW/phase_a_audio" "train-clean-100.tar.gz"       "LS tc100 (5.9G)" &
adl1 "$CN/60/train-clean-100.tar.gz"     "$RAW/phase_a_audio" "libritts_clean100.tar.gz"        "LT tc100 (7.2G)" &
adl1 "$CN/18/data_thchs30.tgz"            "$RAW/phase_a_audio" "thchs30.tgz"                     "THCHS-30 (6G)" &
adl1 "$CN/111/test.tar.gz"               "$RAW/phase_a_audio" "aishell4_test.tar.gz"            "AISHELL-4 test (4.9G)" &
adl1 "$CN/95/thorsten-de_v02.tgz"          "$RAW/phase_a_audio" "thorsten_de_tgs.tz"             "German TTS (2.8G)" &
adl1 "$CN/113/sound.tgz"                 "$RAW/phase_a_audio" "seoul_corpus_sound.tgz"          "Seoul Corpus (2.4G)" &
adl1 "$CN/67/tedx_spanish_corpus.tgz"      "$RAW/phase_a_audio" "tedx_spanish.tar.gz"             "TEDx Spanish (2.2G)" &
adl1 "$CN/39/LDC2006S37.tar.gz"           "$RAW/phase_a_audio" "cmu_arctic.tgz"                  "CMU Arctic (2G)" &
adl1 "$CN/68/test_set.tar.gz"            "$RAW/phase_a_audio" "magicdata_read_test.tar.gz"       "MagicData test (2G)" &
adl1 "$CN/68/dev_set.tar.gz"             "$RAW/phase_a_audio" "magicdata_read_dev.tar.gz"        "MagicData dev (1G)" &
adl1 "$CN/18/test-noise.tgz"             "$RAW/phase_a_audio" "thchs30_noise.tar.gz"            "THCHS noise (1.8G)" &
adl1 "$CN/13/RWCP.tar.gz"                "$RAW/phase_a_audio" "RWCP_sound_scene.tar.gz"         "RWCP (1.4G)" &

# SMALL files
for f in dev-clean dev-other test-clean test-other; do
    adl1 "$CN/12/${f}.tar.gz" "$RAW/phase_a_audio" "${f}.tar.gz" "LS ${f}" &
done
for f in dev-clean dev-other test-clean test-other; do
    adl1 "$CN/60/${f}.tar.gz" "$RAW/phase_a_audio" "libritts_${f}.tar.gz" "LT ${f}" &
done
for c in 0 1 2 3 4 5 6 7 8 9 a b c d e f; do
    adl1 "$CN/35/asr_javanese_${c}.zip" "$RAW/phase_a_audio/voxforge" "jav_${c}.zip" "Jav ${c}" &
    adl1 "$CN/53/asr_bengali_${c}.zip"   "$RAW/phase_a_audio/voxforge" "ben_${c}.zip" "Ben ${c}" &
done
for f in bea_Angry bea_Neutral sam_Angry sam_Neutral jenie_Angry bea_Sleepy sam_Amused bea_Disgusted; do
    adl1 "$CN/115/${f}.tar.gz" "$RAW/phase_a_audio/emov" "${f}.tar.gz" "EmoV ${f}" &
done
adl1 "$CN/58/pansori-tedxkr-corpus-1.0.tar.gz" "$RAW/phase_a_audio" "pansori_tedxkr.tar.gz" "Pansori TEDxKR" &
adl1 "$CN/97/KoreanReadSpeechCorpus.tar.gz"   "$RAW/phase_a_audio" "deeply_korean.tar.gz" "Deeply Korean" &
adl1 "$CN/108/AR.tgz" "$RAW/phase_a_audio" "mediaspeech_AR.tgz" "MediaSpeech AR" &
adl1 "$CN/108/ES.tgz" "$RAW/phase_a_audio" "mediaspeech_ES.tgz" "MediaSpeech ES" &
adl1 "$CN/108/FR.tgz" "$RAW/phase_a_audio" "mediaspeech_FR.tgz" "MediaSpeech FR" &
adl1 "$CN/108/TR.tgz" "$RAW/phase_a_audio" "mediaspeech_TR.tgz" "MediaSpeech TR" &
adl1 "https://github.com/karoldvl/ESC-50/archive/master.zip" "$RAW/phase_a_audio" "esc50.zip" "ESC-50 Audio" &

wait; log "[G1] ALL OpenSLR launched ($(date +%H:%M:%S))"

# ========== GROUP 2: WIKIPEDIA (sequential, avoid 429) ==========
log "[G2] Wikipedia - sequential download"
AOPTS_WIKI="--check-certificate=false --max-tries=10 --retry-wait=10 --timeout=900 --connect-timeout=30 -s 1 --max-concurrent-downloads=1 --auto-file-renaming=false --allow-overwrite=true"

BIG_WIKIS="en de fr es ja ru pt it ar hi ko zh vi th id sv cs pl tr uk he fa bn te nl eu el hu ka ms sw ca no fi da ro bg hr sk lt sl sr lv et af"
SMALL_WIKIS="is hy my ne pa ur az bs gl ka kk ky mn sq ta uz"

for lang in $BIG_WIKIS $SMALL_WIKIS; do
    wf="$RAW/phase_b_text/wiki_${lang}.xml.bz2"
    if [ -f "$wf" ] && [ $(stat -c%s "$wf" 2>/dev/null || echo 0) -gt 1048576 ]; then
        continue
    fi
    log ">> [Wiki] $lang"
    env LD_LIBRARY_PATH="$LIBDIR" $ARIA2 $AOPTS_WIKI \
        -d "$RAW/phase_b_text" -o "wiki_${lang}.xml.bz2" \
        "${WIKI}/${lang}wiki/latest/${lang}wiki-latest-pages-articles.xml.bz2" \
        >> "$LOGS/aria2_g2.log" 2>&1
    log "<< [Wiki] $lang done ($(( $(stat -c%s "$wf" 2>/dev/null || echo 0) / 1048576 )) MB)"
    sleep 2
done
log "[G2] ALL Wikipedia done ($(date +%H:%M:%S))"

# ========== GROUP 3: FAST CDN (Google/GitHub - USE SPLIT!) ==========
log "[G3] Fast CDN (split=16)"
AOPTS_F="--check-certificate=false --max-tries=5 --retry-wait=3 --timeout=600 --connect-timeout=30 --split=16 --min-split-size=1M --max-connection-per-server=16 --auto-file-renaming=false --allow-overwrite=true"

adl_f() {
    local url="$1" dir="$2" out="$3" name="${4:-$out}"
    log ">> [FAST] $name"
    mkdir -p "$dir"
    if [ -f "$dir/$out" ] && [ $(stat -c%s "$dir/$out" 2>/dev/null || echo 0) -gt 1048576 ]; then
        log "   SKIP ($(du -sh "$dir/$out" | awk '{print $1}'))"
        return
    fi
    env LD_LIBRARY_PATH="$LIBDIR" nohup $ARIA2 $AOPTS_F \
        -d "$dir" -o "$out" "$url" >> "$LOGS/aria2_g3.log" 2>&1 &
}

adl_f "https://dl.google.com/android/studio/install/2024.2.1.11/android-studio-2024.2.1.11-windows.exe" "$RAW/phase_c_code" "android_studio.exe" "Android Studio (1.2G)" &
adl_f "https://releases.ubuntu.com/24.04/ubuntu-24.04-desktop-amd64.iso" "$RAW/phase_c_code" "ubuntu_24.04.iso" "Ubuntu ISO (4.7G)" &
adl_f "https://go.dev/dl/go1.22.0.linux-arm64.tar.gz" "$RAW/phase_c_code" "go1.22.linux-arm64.tar.gz" "Go ARM64" &
adl_f "https://cdn.azul.com/zulu/bin/zulu17.48.15-ca-jdk17.0.13-linux_aarch64.tar.gz" "$RAW/phase_c_code" "zulu_jdk17_arm64.tar.gz" "Zulu JDK17" &
adl_f "https://archive.apache.org/dist/spark/spark-3.5.3-bin-hadoop3.tgz" "$RAW/phase_c_code" "spark-3.5.3.tgz" "Apache Spark" &
adl_f "https://nodejs.org/dist/v20.11.0/node-v20.11.0-linux-arm64.tar.xz" "$RAW/phase_c_code" "node-v20.linux-arm64.tar.xz" "Node.js 20" &
adl_f "https://www.python.org/ftp/python/3.12.2/Python-3.12.2.tgz" "$RAW/phase_c_code" "Python-3.12.2.tgz" "Python Src" &
adl_f "https://static.rust-lang.org/rustup/dist/aarch64-unknown-linux-gnu/rustup-init" "$RAW/phase_c_code" "rustup-init-aarch64" "Rust Init" &
adl_f "https://github.com/conda-forge/miniforge/releases/download/24.9.2-0/Miniforge3-Linux-aarch64.sh" "$RAW/phase_c_code" "miniforge_arm64.sh" "Miniforge" &
adl_f "https://cdimage.debian.org/debian-cd/current/arm64/iso-cd/debian-12.7.0-arm64-netinst.iso" "$RAW/phase_c_code" "debian12_arm64_netinst.iso" "Debian ARM64" &
adl_f "https://download.java.net/java/GA/jdk21.0.6/fc1197c228744e71b3bb50d7af426ea5/7/GPL/openjdk-21.0.6_linux-aarch64_bin.tar.gz" "$RAW/phase_c_code" "openjdk21_linux_aarch64.tar.gz" "OpenJDK21" &
adl_f "https://download.fedoraproject.org/pub/fedora/linux/releases/41/Everything/aarch64/iso/Fedora-Workstation-netinst-aarch64-41-1.14.iso" "$RAW/phase_c_code" "fedora41_workstation.iso" "Fedora41" &
# LLVM from GitHub - use single connection
adl1 "https://github.com/llvm/llvm-project/releases/download/llvmorg-18.1.0/clang+llvm-18.1.0-aarch64-linux-gnu.tar.xz" "$RAW/phase_c_code" "clang-llvm-18-aarch64.tar.xz" "LLVM Clang" &

wait; log "[G3] ALL Fast CDN launched ($(date +%H:%M:%S))"

# ========== GROUP 4: HuggingFace Dialects ==========
log "[G4] HF Dialects (no split)"
HF="https://hf-mirror.com/datasets"
adl1 "$HF/CZLC/CantoneseASR/resolve/mainDATA_ROOT/train.tar.gz"       "$RAW/phase_d_dialect" "cantonese_asr.tar.gz" "Cantonese ASR" &
adl1 "$HF/Common-Voice/common_voice_zh_HK/resolve/main/train.parquet" "$RAW/phase_d_dialect" "commonvoice_hk.parquet" "CV HK" &
adl1 "$HF/ASLP-lab/WenetSpeech-Chuan/resolve/mainDATA_ROOT/train.tar.gz" "$RAW/phase_d_dialect" "wenetspeech_chuan.tar.gz" "Wenet Chuan" &
adl1 "$HF/Common-Voice/common_voice_zh_TW/resolve/main/train.parquet" "$RAW/phase_d_dialect" "commonvoice_tw.parquet" "CV TW" &
adl1 "$HF/google/fleurs/resolve/mainDATA_ROOT/zh_CN/train.parquet"      "$RAW/phase_d_dialect" "fleurs_zhcn.parquet" "FLEURS ZH" &
adl1 "$HF/google/fleurs/resolve/mainDATA_ROOT/zh_HK/train.parquet"      "$RAW/phase_d_dialect" "fleurs_zhhk.parquet" "FLEURS HK" &
adl1 "$HF/google/fleurs/resolve/mainDATA_ROOT/zh_TW/train.parquet"      "$RAW/phase_d_dialect" "fleurs_zhtw.parquet" "FLEURS TW" &
adl1 "$HF/google/fleurs/resolve/mainDATA_ROOT/yue_Hant/train.parquet"   "$RAW/phase_d_dialect" "fleurs_yue.parquet" "FLEURS Yue" &
wait; log "[G4] ALL Dialects launched ($(date +%H:%M:%S))"

# Final status
sleep 15
echo ""
echo "========== FINAL STATUS =========="
echo "aria2c procs: $(ps aux | grep 'aria2c.*-d' | grep -v grep | wc -l)"
TOTAL=0; fc=0
for f in $(find "$RAW" -type f 2>/dev/null); do sz=$(stat -c%s "$f" 2>/dev/null||echo 0); TOTAL=$((TOTAL+sz)); fc=$((fc+1)); done
echo "Total downloaded: $((TOTAL/1048576)) MB ($((TOTAL/1073741824)) GB) in $fc files"
du -sh "$RAW"/phase_* 2>/dev/null
df -h NAS_VOLUME | tail -1
log "=== DOWNLOAD MANAGER EXITED ==="
'''

b64_script = base64.b64encode(SCRIPT.encode('utf-8')).decode('ascii')

# Write script to NAS
print("[1/3] Uploading script to NAS...")
run(f'mkdir -p "{DD}/logs"')
out, err = run(f'echo "{b64_script}" | base64 -d > "{DD}/download_v7_optimized.sh" && chmod +x "{DD}/download_v7_optimized.sh" && echo OK')
print(f"Upload: {out}")

# Run in BACKGROUND on NAS (nohup, detach from SSH)
print("\n[2/3] Launching downloads in BACKGROUND on NAS...")
out, err = run(f'nohup bash "{DD}/download_v7_optimized.sh" > "{DD}/logs/v7_launch.log" 2>&1 & echo PID=$!')
print(f"Launch result: {out}")

# Wait for processes to start
time.sleep(5)

# Check status
print("\n[3/3] Checking status...")
out, err = run(f'''
echo "--- Aria2c processes ---"
ps aux | grep aria2c | grep -v grep | wc -l
echo "--- Recent logs ---"
tail -20 "{DD}/logs/aria2.log" 2>/dev/null || echo "(no log yet)"
echo "--- Disk usage ---"
du -sh "{DD}/raw"/phase_* 2>/dev/null
df -h NAS_VOLUME | tail -1
''')
print(out)

client.close()
print("\nDone! Script is running in background on NAS.")
