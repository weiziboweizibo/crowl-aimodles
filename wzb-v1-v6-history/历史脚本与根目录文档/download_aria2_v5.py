import paramiko
import base64

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=180):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

SCRIPT = r'''
SD=$(find NAS_VOLUME -name "00_setup_nas.sh" -type f 2>/dev/null | head -1 | xargs dirname 2>/dev/null)
DD=$(dirname "$SD")
RAW="$DD/raw"
LOGS="$DD/logs"
ARIA2='NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c'
LIBDIR='NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib'
CN="https://openslr.magicdatatech.com/resources"
WIKI="https://dumps.wikimedia.org"

pkill -9 -f 'curl.*-o' 2>/dev/null; pkill -9 -f aria2c 2>/dev/null | grep -v 7748 || true
sleep 2

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOGS/aria2.log"; }
log "=== ARIA2C v5 (CMD-LINE MODE) ==="

AOPTS="--check-certificate=false --max-tries=5 --retry-wait=3 --timeout=600 --connect-timeout=30 --split=16 --min-split-size=1M --max-connection-per-server=16"

adl() {
    local url="$1" dir="$2" out="$3" name="${4:-$out}"
    log ">> $name"
    mkdir -p "$dir"
    env LD_LIBRARY_PATH="$LIBDIR" nohup $ARIA2 $AOPTS \
        -d "$dir" -o "$out" "$url" \
        >> "$LOGS/aria2_all.log" 2>&1 &
}

# ========== PHASE-A: AUDIO (biggest first!) ==========
log "[A] Launching Audio downloads..."

# LibriSpeech (SLR12)
adl "$CN/12/train-other-500.tar.gz"   "$RAW/phase_a_audio" "train-other-500.tar.gz" "LibriSpeech other500 (28G)" &
adl "$CN/12/train-clean-360.tar.gz"   "$RAW/phase_a_audio" "train-clean-360.tar.gz" "LibriSpeech clean360 (21G)" &
adl "$CN/60/train-other-500.tar.gz"   "$RAW/phase_a_audio" "libritts_to500.tar.gz"     "LibriTTS other500 (42G)" &
adl "$CN/60/train-clean-360.tar.gz"   "$RAW/phase_a_audio" "libritts_clean360.tar.gz"   "LibriTTS clean360 (26G)" &
adl "$CN/109/hi_fi_tts_v0.tar.gz"         "$RAW/phase_a_audio" "hifi_tts_v0.tar.gz"         "HiFi-TTS v0 (39G)" &
adl "$CN/68/train_set.tar.gz"           "$RAW/phase_a_audio" "magicdata_read_train.tar.gz" "MagicData Read train (49G)" &
adl "$CN/82/cn-celeb_v2.tar.gz"          "$RAW/phase_a_audio" "cn_celeb_v2.tar.gz"          "CN-Celeb v2 (21G)" &
adl "$CN/111/train_L.tar.gz"            "$RAW/phase_a_audio" "aishell4_train_L.tar.gz"      "AISHELL-4 L (24G)" &
adl "$CN/87/mobvoi_hotword_dataset.tgz" "$RAW/phase_a_audio" "mobvoi_hotwords.tgz"        "Mobvoi Hotwords (17G)" &
adl "$CN/114/golos_opus.tar.gz"          "$RAW/phase_a_audio" "golos_opus.tar.gz"           "Golos Russian (17G)" &
adl "$CN/93/data_aishell3.tgz"           "$RAW/phase_a_audio" "aishell3.tgz"               "AISHELL-3 (18G)" &
adl "$CN/33/data_aishell.tgz"            "$RAW/phase_a_audio" "aishell1.tgz"               "AISHELL-1 (15G)" &

# Medium files
adl "$CN/12/train-clean-100.tar.gz"   "$RAW/phase_a_audio" "train-clean-100.tar.gz" "LibriSpeech tc100 (5.9G)" &
adl "$CN/60/train-clean-100.tar.gz"   "$RAW/phase_a_audio" "libritts_clean100.tar.gz"   "LibriTTS tc100 (7.2G)" &
adl "$CN/47/primewords_md_2018_set1.tar.gz" "$RAW/phase_a_audio" "primewords_chinese.tar.gz"  "Primewords CN (8.4G)" &
adl "$CN/40/zeroth_korean.tar.gz"       "$RAW/phase_a_audio" "korean_zeroth.tar.gz"       "Korean Zeroth (9.6G)" &
adl "$CN/96/ruls_data.tar.gz"           "$RAW/phase_a_audio" "ruls_russian.tar.gz"         "RuLS Russian (8.5G)" &
adl "$CN/38/ST-CMDS-20170001_1-OS.tar.gz" "$RAW/phase_a_audio" "freest_chinese.tar.gz"       "Free ST CN (7.7G)" &
adl "$CN/17/musan.tar.gz"               "$RAW/phase_a_audio" "musan.tar.gz"                "MUSAN noise (10G)" &
adl "$CN/111/train_S.tar.gz"            "$RAW/phase_a_audio" "aishell4_train_S.tar.gz"      "AISHELL-4 S (13G)" &
adl "$CN/68/test_set.tar.gz"            "$RAW/phase_a_audio" "magicdata_read_test.tar.gz"   "MagicData test (2G)" &
adl "$CN/18/data_thchs30.tgz"           "$RAW/phase_a_audio" "thchs30.tgz"                "THCHS-30 (6G)" &
adl "$CN/95/thorsten-de_v02.tgz"         "$RAW/phase_a_audio" "thorsten_de_tts.tgz"         "German TTS (2.8G)" &
adl "$CN/39/LDC2006S37.tar.gz"           "$RAW/phase_a_audio" "cmu_arctic.tgz"              "CMU Arctic (2G)" &
adl "$CN/113/sound.tgz"                 "$RAW/phase_a_audio" "seoul_corpus_sound.tgz"      "Seoul Corpus (2.4G)" &
adl "$CN/67/tedx_spanish_corpus.tgz"     "$RAW/phase_a_audio" "tedx_spanish.tar.gz"         "TEDx Spanish (2.2G)" &
adl "$CN/114/kenlms.tar.gz"              "$RAW/phase_a_audio" "golos_kenlms.tar.gz"          "Golos kenlms (4.4G)" &
adl "$CN/18/test-noise.tgz"             "$RAW/phase_a_audio" "thchs30_noise.tar.gz"         "THCHS-30 noise (1.8G)" &
adl "$CN/68/dev_set.tar.gz"             "$RAW/phase_a_audio" "magicdata_read_dev.tar.gz"    "MagicData dev (1G)" &

# Small files + rest
adl "$CN/12/dev-clean.tar.gz"           "$RAW/phase_a_audio" "dev-clean.tar.gz"             "LS dev-clean" &
adl "$CN/12/test-clean.tar.gz"          "$RAW/phase_a_audio" "test-clean.tar.gz"            "LS test-clean" &
adl "$CN/12/dev-other.tar.gz"           "$RAW/phase_a_audio" "dev-other.tar.gz"             "LS dev-other" &
adl "$CN/12/test-other.tar.gz"          "$RAW/phase_a_audio" "test-other.tar.gz"            "LS test-other" &
adl "$CN/60/dev-clean.tar.gz"           "$RAW/phase_a_audio" "libritts_dev_clean.tar.gz"      "LT dev-clean" &
adl "$CN/60/dev-other.tar.gz"           "$RAW/phase_a_audio" "libritts_dev_other.tar.gz"      "LT dev-other" &
adl "$CN/60/test-clean.tar.gz"          "$RAW/phase_a_audio" "libritts_test_clean.tar.gz"     "LT test-clean" &
adl "$CN/60/test-other.tar.gz"          "$RAW/phase_a_audio" "libritts_test_other.tar.gz"     "LT test-other" &
adl "$CN/111/train_M.tar.gz"            "$RAW/phase_a_audio" "aishell4_train_M.tar.gz"      "AISHELL-4 M (6.6G)" &
adl "$CN/111/test.tar.gz"               "$RAW/phase_a_audio" "aishell4_test.tar.gz"         "AISHELL-4 test (4.9G)" &
adl "$CN/58/pansori-tedxkr-corpus-1.0.tar.gz" "$RAW/phase_a_audio" "pansori_tedxkr.tar.gz"        "Pansori TEDxKR (167M)" &
adl "$CN/97/KoreanReadSpeechCorpus.tar.gz"  "$RAW/phase_a_audio" "deeply_korean.tar.gz"         "Deeply Korean (268M)" &
adl "$CN/108/AR.tgz"                   "$RAW/phase_a_audio" "mediaspeech_AR.tgz"            "MediaSpeech AR (606M)" &
adl "$CN/108/ES.tgz"                   "$RAW/phase_a_audio" "mediaspeech_ES.tgz"            "MediaSpeech ES (579M)" &
adl "$CN/108/FR.tgz"                   "$RAW/phase_a_audio" "mediaspeech_FR.tgz"            "MediaSpeech FR (631M)" &
adl "$CN/108/TR.tgz"                   "$RAW/phase_a_audio" "mediaspeech_TR.tgz"            "MediaSpeech TR (613M)" &
adl "$CN/13/RWCP.tar.gz"                "$RAW/phase_a_audio" "RWCP_sound_scene.tar.gz"        "RWCP Sound (1.4G)" &
adl "https://github.com/karoldvl/ESC-50/archive/master.zip" "$RAW/phase_a_audio" "esc50.zip"                    "ESC-50 Audio" &
# VoxForge Javanese (16 parts)
for c in 0 1 2 3 4 5 6 7 8 9 a b c d e f; do
    adl "$CN/35/asr_javanese_${c}.zip" "$RAW/phase_a_audio/voxforge" "jav_${c}.zip" "Javanese ${c}" &
done
# VoxForge Bengali (16 parts)
for c in 0 1 2 3 4 5 6 7 8 9 a b c d e f; do
    adl "$CN/53/asr_bengali_${c}.zip" "$RAW/phase_a_audio/voxforge" "ben_${c}.zip" "Bengali ${c}" &
done
# EmoV-DB
for f in bea_Angry bea_Neutral sam_Angry sam_Neutral jenie_Angry bea_Sleepy sam_Amused bea_Disgusted; do
    adl "$CN/115/${f}.tar.gz" "$RAW/phase_a_audio/emov" "${f}.tar.gz" "EmoV ${f}" &
done

wait; log "[A] All Audio launched"

# ========== PHASE-B: WIKIPEDIA ==========
log "[B] Launching Wikipedia..."
for lang in en zh de fr es ja ru pt it ar hi ko vi th id sv cs pl tr uk he fa bn te nl eu el hu ka ms sw ca no fi da ro bg hr sk lt sl sr lv et af; do
    adl "${WIKI}/${lang}wiki/latest/${lang}wiki-latest-pages-articles.xml.bz2" \
        "$RAW/phase_b_text" "wiki_${lang}.xml.bz2" "Wiki ${lang}" &
done
wait; log "[B] Wikipedia launched"

# ========== PHASE-C: CODE TOOLS ==========
log "[C] Launching Code tools..."
adl "https://dl.google.com/android/studio/install/2024.2.1.11/android-studio-2024.2.1.11-windows.exe" "$RAW/phase_c_code" "android_studio.exe" "Android Studio" &
adl "https://releases.ubuntu.com/24.04/ubuntu-24.04-desktop-amd64.iso" "$RAW/phase_c_code" "ubuntu_24.04.iso" "Ubuntu ISO" &
adl "https://go.dev/dl/go1.22.0.linux-arm64.tar.gz" "$RAW/phase_c_code" "go1.22.linux-arm64.tar.gz" "Go Compiler" &
adl "https://cdn.azul.com/zulu/bin/zulu17.48.15-ca-jdk17.0.13-linux_aarch64.tar.gz" "$RAW/phase_c_code" "zulu_jdk17_arm64.tar.gz" "Zulu JDK17" &
adl "https://archive.apache.org/dist/spark/spark-3.5.3-bin-hadoop3.tgz" "$RAW/phase_c_code" "spark-3.5.3.tgz" "Apache Spark" &
adl "https://nodejs.org/dist/v20.11.0/node-v20.11.0-linux-arm64.tar.xz" "$RAW/phase_c_code" "node-v20.linux-arm64.tar.xz" "Node.js 20" &
adl "https://www.python.org/ftp/python/3.12.2/Python-3.12.2.tgz" "$RAW/phase_c_code" "Python-3.12.2.tgz" "Python Source" &
adl "https://github.com/llvm/llvm-project/releases/download/llvmorg-18.1.0/clang+llvm-18.1.0-aarch64-linux-gnu.tar.xz" "$RAW/phase_c_code" "clang-llvm-18-aarch64.tar.xz" "LLVM Clang" &
adl "https://static.rust-lang.org/rustup/dist/aarch64-unknown-linux-gnu/rustup-init" "$RAW/phase_c_code" "rustup-init-aarch64" "Rust Toolchain" &
adl "https://github.com/conda-forge/miniforge/releases/download/24.9.2-0/Miniforge3-Linux-aarch64.sh" "$RAW/phase_c_code" "miniforge_arm64.sh" "Miniforge" &
adl "https://cdimage.debian.org/debian-cd/current/arm64/iso-cd/debian-12.7.0-arm64-netinst.iso" "$RAW/phase_c_code" "debian12_arm64_netinst.iso" "Debian ARM64" &
adl "https://download.java.net/java/GA/jdk21.0.6/fc1197c228744e71b3bb50d7af426ea5/7/GPL/openjdk-21.0.6_linux-aarch64_bin.tar.gz" "$RAW/phase_c_code" "openjdk21_linux_aarch64.tar.gz" "OpenJDK21" &
adl "https://download.fedoraproject.org/pub/fedora/linux/releases/41/Everything/aarch64/iso/Fedora-Workstation-netinst-aarch64-41-1.14.iso" "$RAW/phase_c_code" "fedora41_workstation.iso" "Fedora41" &
wait; log "[C] Code tools launched"

# ========== PHASE-D: DIALECTS ==========
log "[D] Launching Dialects..."
HF="https://hf-mirror.com/datasets"
adl "$HF/CZLC/CantoneseASR/resolve/mainDATA_ROOT/train.tar.gz"       "$RAW/phase_d_dialect" "cantonese_asr.tar.gz" "Cantonese ASR" &
adl "$HF/Common-Voice/common_voice_zh_HK/resolve/main/train.parquet" "$RAW/phase_d_dialect" "commonvoice_hk.parquet" "CommonVoice HK" &
adl "$HF/ASLP-lab/WenetSpeech-Chuan/resolve/mainDATA_ROOT/train.tar.gz" "$RAW/phase_d_dialect" "wenetspeech_chuan.tar.gz" "WenetSpeech Chuan" &
adl "$HF/Common-Voice/common_voice_zh_TW/resolve/main/train.parquet" "$RAW/phase_d_dialect" "commonvoice_tw.parquet" "CommonVoice TW" &
adl "$HF/google/fleurs/resolve/mainDATA_ROOT/zh_CN/train.parquet"      "$RAW/phase_d_dialect" "fleurs_zhcn.parquet" "FLEURS zh_CN" &
adl "$HF/google/fleurs/resolve/mainDATA_ROOT/zh_HK/train.parquet"      "$RAW/phase_d_dialect" "fleurs_zhhk.parquet" "FLEURS zh_HK" &
adl "$HF/google/fleurs/resolve/mainDATA_ROOT/zh_TW/train.parquet"      "$RAW/phase_d_dialect" "fleurs_zhtw.parquet" "FLEURS zh_TW" &
adl "$HF/google/fleurs/resolve/mainDATA_ROOT/yue_Hant/train.parquet"   "$RAW/phase_d_dialect" "fleurs_yue.parquet" "FLEURS Cantonese" &
wait; log "[D] Dialects launched"

sleep 20

echo ""
echo "========== FINAL STATUS =========="
echo "aria2c processes: $(ps aux | grep '$ARIA2.*-d' | grep -v grep | wc -l)"
echo ""

TOTAL=0; fc=0
for f in $(find "$RAW" -type f 2>/dev/null); do sz=$(stat -c%s "$f" 2>/dev/null||echo 0); TOTAL=$((TOTAL+sz)); fc=$((fc+1)); done
echo "Total: $((TOTAL/1048576)) MB ($((TOTAL/1073741824)) GB) in $fc files"
echo ""
du -sh "$RAW"/phase_* 2>/dev/null
echo ""
find "$RAW" -type f -size +10485760 -mmin -3 2>/dev/null | while IFS= read -r f; do sz=$(stat -c%s "$f"); printf "%10d MB  %s\n" $((sz/1048576)) "$(echo $f|sed"s|$RAW/||")"; done | sort -rn | head -20 || echo "(downloading...)"
df -h NAS_VOLUME | tail -1
'''

b64_script = base64.b64encode(SCRIPT.encode('utf-8')).decode('ascii')
out, err = run(f'echo "{b64_script}" | base64 -d | bash', 300)
print(out)
if err:
    print('STDERR:', err[:500])

client.close()
print('\n[+] ARIA2C v5 CMD-LINE MODE LAUNCHED!')