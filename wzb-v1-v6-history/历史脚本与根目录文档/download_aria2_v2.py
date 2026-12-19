import paramiko
import base64

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=180):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

# Generate the COMPLETE script as one big base64 blob
# This time using absolute paths and explicit env for LD_LIBRARY_PATH
SCRIPT = r'''
SD=$(find NAS_VOLUME -name "00_setup_nas.sh" -type f 2>/dev/null | head -1 | xargs dirname 2>/dev/null)
DD=$(dirname "$SD")
RAW="$DD/raw"
LOGS="$DD/logs"
ARIA2='NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c'
LIBDIR='NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib'
CN="https://openslr.magicdatatech.com/resources"
WIKI="https://dumps.wikimedia.org"

mkdir -p "$RAW/phase_a_audio" "$RAW/phase_b_text" "$RAW/phase_c_code" "$RAW/phase_d_dialect" \
     "$RAW/phase_a_audio/emov" "$RAW/phase_a_audio/voxforge"

# Kill everything old
pkill -9 -f 'curl.*-o' 2>/dev/null; pkill -9 -f aria2c 2>/dev/null | grep -v 7748 || true
sleep 2

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOGS/aria2.log"; }
log "=== ARIA2C v2 START ==="

# Aria2 common options as a variable (to avoid repetition)
AOPTS="--check-certificate=false --max-tries=5 --retry-wait=3 --timeout=120 --connect-timeout=30 --split=16 --min-split-size=1M --max-connection-per-server=16 --max-concurrent-downloads=8 --continue=true --allow-overwrite=true --auto-file-renaming=false --summary-interval=10"

# Helper: run aria2c with proper LD_LIBRARY_PATH
aria() {
    local LIST="$1"
    local NAME="$2"
    log "[START] $NAME"
    env LD_LIBRARY_PATH="$LIBDIR" nohup $ARIA2 $AOPTS -i "$LIST" \
        --log="$LOGS/aria2_${NAME}.log" > "$LOGS/aria2_${NAME}.out" 2>&1 &
    local pid=$!
    log "[PID] $NAME = $pid"
}

# ============================================================
#  Write download lists DIRECTLY (absolute paths)
# ============================================================
LA="/tmp/aria2_list_a.txt"
LB="/tmp/aria2_list_b.txt"
LC="/tmp/aria2_list_c.txt"
LD="/tmp/aria2_list_d.txt"

# Phase-A: All Audio datasets
cat > "$LA" << 'EOF'
https://openslr.magicdatatech.com/resources/12/train-clean-100.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=librispeech_tc100.tar.gz
https://openslr.magicdatatech.com/resources/12/train-clean-360.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=librispeech_tc360.tar.gz
https://openslr.magicdatatech.com/resources/12/train-other-500.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=librispeech_to500.tar.gz
https://openslr.magicdatatech.com/resources/12/dev-clean.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=librispeech_dev_clean.tar.gz
https://openslr.magicdatatech.com/resources/12/test-clean.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=librispeech_test_clean.tar.gz
https://openslr.magicdatatech.com/resources/12/dev-other.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=librispeech_dev_other.tar.gz
https://openslr.magicdatatech.com/resources/12/test-other.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=librispeech_test_other.tar.gz
https://openslr.magicdatatech.com/resources/60/train-clean-100.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=libritts_tc100.tar.gz
https://openslr.magicdatatech.com/resources/60/train-clean-360.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=libritts_tc360.tar.gz
https://openslr.magicdatatech.com/resources/60/train-other-500.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=libritts_to500.tar.gz
https://openslr.magicdatatech.com/resources/60/dev-clean.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=libritts_dev_clean.tar.gz
https://openslr.magicdatatech.com/resources/60/dev-other.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=libritts_dev_other.tar.gz
https://openslr.magicdatatech.com/resources/60/test-clean.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=libritts_test_clean.tar.gz
https://openslr.magicdatatech.com/resources/60/test-other.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=libritts_test_other.tar.gz
https://openslr.magicdatatech.com/resources/33/data_aishell.tgz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=aishell1.tgz
https://openslr.magicdatatech.com/resources/93/data_aishell3.tgz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=aishell3.tgz
https://openslr.magicdatatech.com/resources/111/train_L.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=aishell4_train_L.tar.gz
https://openslr.magicdatatech.com/resources/111/train_M.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=aishell4_train_M.tar.gz
https://openslr.magicdatatech.com/resources/111/train_S.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=aishell4_train_S.tar.gz
https://openslr.magicdatatech.com/resources/111/test.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=aishell4_test.tar.gz
https://openslr.magicdatatech.com/resources/18/data_thchs30.tgz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=thchs30.tgz
https://openslr.magicdatatech.com/resources/18/test-noise.tgz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=thchs30_noise.tar.gz
https://openslr.magicdatatech.com/resources/38/ST-CMDS-20170001_1-OS.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=freest_chinese.tar.gz
https://openslr.magicdatatech.com/resources/47/primewords_md_2018_set1.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=primewords_chinese.tar.gz
https://openslr.magicdatatech.com/resources/87/mobvoi_hotword_dataset.tgz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=mobvoi_hotwords.tgz
https://openslr.magicdatatech.com/resources/82/cn-celeb_v2.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=cn_celeb_v2.tar.gz
https://openslr.magicdatatech.com/resources/68/train_set.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=magicdata_read_train.tar.gz
https://openslr.magicdatatech.com/resources/68/dev_set.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=magicdata_read_dev.tar.gz
https://openslr.magicdatatech.com/resources/68/test_set.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=magicdata_read_test.tar.gz
https://openslr.magicdatatech.com/resources/109/hi_fi_tts_v0.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=hifi_tts_v0.tar.gz
https://openslr.magicdatatech.com/resources/39/LDC2006S37.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=cmu_arctic.tgz
https://openslr.magicdatatech.com/resources/95/thorsten-de_v02.tgz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=thorsten_de_tts.tgz
https://openslr.magicdatatech.com/resources/40/zeroth_korean.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=korean_zeroth.tar.gz
https://openslr.magicdatatech.com/resources/96/ruls_data.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=ruls_russian.tar.gz
https://openslr.magicdatatech.com/resources/114/golos_opus.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=golos_opus.tar.gz
https://openslr.magicdatatech.com/resources/114/kenlms.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=golos_kenlms.tar.gz
https://openslr.magicdatatech.com/resources/108/AR.tgz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=mediaspeech_AR.tgz
https://openslr.magicdatatech.com/resources/108/ES.tgz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=mediaspeech_ES.tgz
https://openslr.magicdatatech.com/resources/108/FR.tgz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=mediaspeech_FR.tgz
https://openslr.magicdatatech.com/resources/108/TR.tgz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=mediaspeech_TR.tgz
https://openslr.magicdatatech.com/resources/67/tedx_spanish_corpus.tgz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=tedx_spanish.tar.gz
https://openslr.magicdatatech.com/resources/97/KoreanReadSpeechCorpus.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=deeply_korean.tar.gz
https://openslr.magicdatatech.com/resources/113/sound.tgz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=seoul_corpus_sound.tgz
https://openslr.magicdatatech.com/resources/58/pansori-tedxkr-corpus-1.0.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=pansori_tedxkr.tar.gz
https://openslr.magicdatatech.com/resources/17/musan.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=musan.tar.gz
https://openslr.magicdatatech.com/resources/13/RWCP.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=RWCP_sound_scene.tar.gz
https://github.com/karoldvl/ESC-50/archive/master.zip\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio\tout=esc50.zip
EOF

# Add VoxForge Javanese + Bengali
for c in 0 1 2 3 4 5 6 7 8 9 a b c d e f; do
    echo "https://openslr.magicdatatech.com/resources/35/asr_javanese_${c}.zip\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio/voxforge\tout=jav_${c}.zip" >> "$LA"
    echo "https://openslr.magicdatatech.com/resources/53/asr_bengali_${c}.zip\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio/voxforge\tout=ben_${c}.zip" >> "$LA"
done

# EmoV-DB
for f in bea_Angry bea_Neutral sam_Angry sam_Neutral jenie_Angry bea_Sleepy sam_Amused bea_Disgusted; do
    echo "https://openslr.magicdatatech.com/resources/115/${f}.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio/emov\tout=${f}.tar.gz" >> "$LA"
done

log "Phase-A list: $(wc -l < "$LA") URLs"

# Phase-B: Wikipedia (use tab-separated format for aria2c)
> "$LB"
for lang in en zh de fr es ja ru pt it ar hi ko vi th id sv cs pl tr uk he fa bn te nl eu el hu ka ms sw ca no fi da ro bg hr sk lt sl sr lv et af; do
    echo "${WIKI}/${lang}wiki/latest/${lang}wiki-latest-pages-articles.xml.bz2}\t\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_b_text\tout=wiki_${lang}.xml.bz2" >> "$LB"
done
log "Phase-B list: $(wc -l < "$LB") URLs"

# Phase-C: Code tools + large files
cat > "$LC" << 'EOF'
https://dl.google.com/android/studio/install/2024.2.1.11/android-studio-2024.2.1.11-windows.exe\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_c_code\tout=android_studio.exe
https://releases.ubuntu.com/24.04/ubuntu-24.04-desktop-amd64.iso\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_c_code\tout=ubuntu_24.04.iso
https://go.dev/dl/go1.22.0.linux-arm64.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_c_code\tout=go1.22.linux-arm64.tar.gz
https://cdn.azul.com/zulu/bin/zulu17.48.15-ca-jdk17.0.13-linux_aarch64.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_c_code\tout=zulu_jdk17_arm64.tar.gz
https://archive.apache.org/dist/spark/spark-3.5.3-bin-hadoop3.tgz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_c_code\tout=spark-3.5.3.tgz
https://nodejs.org/dist/v20.11.0/node-v20.11.0-linux-arm64.tar.xz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_c_code\tout=node-v20.linux-arm64.tar.xz
https://www.python.org/ftp/python/3.12.2/Python-3.12.2.tgz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_c_code\tout=Python-3.12.2.tgz
https://github.com/llvm/llvm-project/releases/download/llvmorg-18.1.0/clang+llvm-18.1.0-aarch64-linux-gnu.tar.xz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_c_code\tout=clang-llvm-18-aarch64.tar.xz
https://static.rust-lang.org/rustup/dist/aarch64-unknown-linux-gnu/rustup-init\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_c_code\tout=rustup-init-aarch64
https://github.com/conda-forge/miniforge/releases/download/24.9.2-0/Miniforge3-Linux-aarch64.sh\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_c_code\tout=miniforge_arm64.sh
https://cdimage.debian.org/debian-cd/current/arm64/iso-cd/debian-12.7.0-arm64-netinst.iso\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_c_code\tout=debian12_arm64_netinst.iso
https://download.java.net/java/GA/jdk21.0.6/fc1197c228744e71b3bb50d7af426ea5/7/GPL/openjdk-21.0.6_linux-aarch64_bin.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_c_code\tout=openjdk21_linux_aarch64.tar.gz
https://download.fedoraproject.org/pub/fedora/linux/releases/41/Everything/aarch64/iso/Fedora-Workstation-netinst-aarch64-41-1.14.iso\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_c_code\tout=fedora41_workstation.iso
EOF
log "Phase-C list: $(wc -l < "$LC") URLs"

# Phase-D: Dialects (small, via HuggingFace mirror)
HF="https://hf-mirror.com/datasets"
cat > "$LD" << EOF
${HF}/CZLC/CantoneseASR/resolve/mainDATA_ROOT/train.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_d_dialect\tout=cantonese_asr.tar.gz
${HF}/Common-Voice/common_voice_zh_HK/resolve/main/train.parquet\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_d_dialect\tout=commonvoice_hk.parquet
${HF}/ASLP-lab/WenetSpeech-Chuan/resolve/mainDATA_ROOT/train.tar.gz\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_d_dialect\tout=wenetspeech_chuan.tar.gz
${HF}/Common-Voice/common_voice_zh_TW/resolve/main/train.parquet\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_d_dialect\tout=commonvoice_tw.parquet
${HF}/google/fleurs/resolve/mainDATA_ROOT/zh_CN/train.parquet\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_d_dialect\tout=fleurs_zhcn.parquet
${HF}/google/fleurs/resolve/mainDATA_ROOT/zh_HK/train.parquet\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_d_dialect\tout=fleurs_zhhk.parquet
${HF}/google/fleurs/resolve/mainDATA_ROOT/zh_TW/train.parquet\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_d_dialect\tout=fleurs_zhtw.parquet
${HF}/google/fleurs/resolve/mainDATA_ROOT/yue_Hant/train.parquet\tdir=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_d_dialect\tout=fleurs_yue.parquet
EOF
log "Phase-D list: $(wc -l < "$LD") URLs"

# ============================================================
#  LAUNCH ALL 4 ARIA2C INSTANCES
# ============================================================
log "LAUNCHING ALL..."

aria "$LA" "phaseA" &
aria "$LB" "phaseB" &
aria "$LC" "phaseC" &
aria "$LD" "phaseD" &

wait
sleep 30

echo ""
echo "========== ARIA2C STATUS =========="
echo "Processes:"
ps aux | grep "$ARIA2" | grep -v grep | grep -v 7748 || echo "(checking...)"
echo ""

TOTAL=0; fc=0
for f in $(find "$RAW" -type f 2>/dev/null); do sz=$(stat -c%s "$f" 2>/dev/null || echo 0); TOTAL=$((TOTAL+sz)); fc=$((fc+1)); done
echo "Total: $((TOTAL/1048576)) MB ($((TOTAL/1073741824)) GB) in $fc files"
echo ""

echo "Dir sizes:"
du -sh "$RAW"/phase_* 2>/dev/null
echo ""

echo "Growing files (>10MB, <2min old):"
find "$RAW" -type f -size +10485760 -mmin -2 2>/dev/null | while IFS= read -r f; do
    sz=$(stat -c%s "$f")
    printf "%10d MB  %s\n" $((sz/1048576)) "$(echo $f | sed "s|$RAW/||")"
done | sort -rn | head -15 || echo "(none yet)"
echo ""

df -h NAS_VOLUME | tail -1
'''

b64_script = base64.b64encode(SCRIPT.encode('utf-8')).decode('ascii')

out, err = run(f'echo "{b64_script}" | base64 -d | bash', 180)
print(out)
if err:
    print('STDERR:', err[:500])

client.close()
print('\n[+] Done!')