import paramiko
import base64

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=180):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

# This time we use printf to generate REAL tab characters
SCRIPT = r'''
SD=$(find NAS_VOLUME -name "00_setup_nas.sh" -type f 2>/dev/null | head -1 | xargs dirname 2>/dev/null)
DD=$(dirname "$SD")
RAW="$DD/raw"
LOGS="$DD/logs"
ARIA2='NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c'
LIBDIR='NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib'
export LD_LIBRARY_PATH="$LIBDIR"

CN="https://openslr.magicdatatech.com/resources"
WIKI="https://dumps.wikimedia.org"

mkdir -p "$RAW/phase_a_audio" "$RAW/phase_b_text" "$RAW/phase_c_code" "$RAW/phase_d_dialect" \
     "$RAW/phase_a_audio/emov" "$RAW/phase_a_audio/voxforge"

pkill -9 -f 'curl.*-o' 2>/dev/null; pkill -9 -f aria2c 2>/dev/null | grep -v 7748 || true
sleep 2

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOGS/aria2.log"; }
log "=== ARIA2C v3 (REAL TABS) ==="

AOPTS="--check-certificate=false --max-tries=5 --retry-wait=3 --timeout=120 --connect-timeout=30 --split=16 --min-split-size=1M --max-connection-per-server=16 --max-concurrent-downloads=8 --continue=true --allow-overwrite=true --summary-interval=10"

# Use printf with actual \t (tab) character
LA="/tmp/a2_a.txt"
LB="/tmp/a2_b.txt"
LC="/tmp/a2_c.txt"
LD="/tmp/a2_d.txt"

> "$LA"
# Phase-A: Audio URLs (one per line with tab-separated dir/out)
for line in \
    "$CN/12/train-clean-100.tar.gz	phase_a_audio	librispeech_tc100.tar.gz" \
    "$CN/12/train-clean-360.tar.gz	phase_a_audio	librispeech_tc360.tar.gz" \
    "$CN/12/train-other-500.tar.gz	phase_a_audio	librispeech_to500.tar.gz" \
    "$CN/12/dev-clean.tar.gz	        phase_a_audio	librispeech_dev_clean.tar.gz" \
    "$CN/12/dev-other.tar.gz	        phase_a_audio	librispeech_dev_other.tar.gz" \
    "$CN/12/test-clean.tar.gz	       phase_a_audio	librispeech_test_clean.tar.gz" \
    "$CN/12/test-other.tar.gz	       phase_a_audio	librispeech_test_other.tar.gz" \
    "$CN/60/train-clean-100.tar.gz	phase_a_audio	libritts_tc100.tar.gz" \
    "$CN/60/train-clean-360.tar.gz	phase_a_audio	libritts_tc360.tar.gz" \
    "$CN/60/train-other-500.tar.gz	phase_a_audio	libritts_to500.tar.gz" \
    "$CN/60/dev-clean.tar.gz	        phase_a_audio	libritts_dev_clean.tar.gz" \
    "$CN/60/dev-other.tar.gz	        phase_a_audio	libritts_dev_other.tar.gz" \
    "$CN/60/test-clean.tar.gz	       phase_a_audio	libritts_test_clean.tar.gz" \
    "$CN/60/test-other.tar.gz	       phase_a_audio	libritts_test_other.tar.gz" \
    "$CN/33/data_aishell.tgz	                phase_a_audio	aishell1.tgz" \
    "$CN/93/data_aishell3.tgz	               phase_a_audio	aishell3.tgz" \
    "$CN/111/train_L.tar.gz	               phase_a_audio	aishell4_train_L.tar.gz" \
    "$CN/111/train_M.tar.gz	               phase_a_audio	aishell4_train_M.tar.gz" \
    "$CN/111/train_S.tar.gz	               phase_a_audio	aishell4_train_S.tar.gz" \
    "$CN/111/test.tar.gz	                      phase_a_audio	aishell4_test.tar.gz" \
    "$CN/18/data_thchs30.tgz	               phase_a_audio	thchs30.tgz" \
    "$CN/18/test-noise.tgz	                       phase_a_audio	thchs30_noise.tar.gz" \
    "$CN/38/ST-CMDS-20170001_1-OS.tar.gz       phase_a_audio	freest_chinese.tar.gz" \
    "$CN/47/primewords_md_2018_set1.tar.gz	      phase_a_audio	primewords_chinese.tar.gz" \
    "$CN/87/mobvoi_hotword_dataset.tgz	        phase_a_audio	mobvoi_hotwords.tgz" \
    "$CN/82/cn-celeb_v2.tar.gz	               phase_a_audio	cn_celeb_v2.tar.gz" \
    "$CN/68/train_set.tar.gz	               phase_a_audio	magicdata_read_train.tar.gz" \
    "$CN/68/dev_set.tar.gz	                       phase_a_audio	magicdata_read_dev.tar.gz" \
    "$CN/68/test_set.tar.gz	                      phase_a_audio	magicdata_read_test.tar.gz" \
    "$CN/109/hi_fi_tts_v0.tar.gz	              phase_a_audio	hifi_tts_v0.tar.gz" \
    "$CN/39/LDC2006S37.tar.gz	                      phase_a_audio	cmu_arctic.tgz" \
    "$CN/95/thorsten-de_v02.tgz	                phase_a_audio	thorsten_de_tts.tgz" \
    "$CN/40/zeroth_korean.tar.gz	              phase_a_audio	korean_zeroth.tar.gz" \
    "$CN/96/ruls_data.tar.gz	                      phase_a_audio	ruls_russian.tar.gz" \
    "$CN/114/golos_opus.tar.gz	              phase_a_audio	golos_opus.tar.gz" \
    "$CN/114/kenlms.tar.gz	                      phase_a_audio	golos_kenlms.tar.gz" \
    "$CN/108/AR.tgz	                              phase_a_audio	mediaspeech_AR.tgz" \
    "$CN/108/ES.tgz	                              phase_a_audio	mediaspeech_ES.tgz" \
    "$CN/108/FR.tgz	                              phase_a_audio	mediaspeech_FR.tgz" \
    "$CN/108/TR.tgz	                              phase_a_audio	mediaspeech_TR.tgz" \
    "$CN/67/tedx_spanish_corpus.tgz	              phase_a_audio	tedx_spanish.tar.gz" \
    "$CN/97/KoreanReadSpeechCorpus.tar.gz	        phase_a_audio	deeply_korean.tar.gz" \
    "$CN/113/sound.tgz	                           phase_a_audio	seoul_corpus_sound.tgz" \
    "$CN/58/pansori-tedxkr-corpus-1.0.tar.gz	      phase_a_audio	pansori_tedxkr.tar.gz" \
    "$CN/17/musan.tar.gz	                          phase_a_audio	musan.tar.gz" \
    "$CN/13/RWCP.tar.gz	                           phase_a_audio	RWCP_sound_scene.tar.gz"; do
    printf "%s\t%s/%s\t%s\n" $(echo "$line") >> "$LA"
done

# VoxForge Javanese + Bengali
for c in 0 1 2 3 4 5 6 7 8 9 a b c d e f; do
    printf "%s\t%s/voxforge\t%s\n" "$CN/35/asr_javanese_${c}.zip" "$RAW/phase_a_audio" "jav_${c}.zip" >> "$LA"
    printf "%s\t%s/voxforge\t%s\n" "$CN/53/asr_bengali_${c}.zip" "$RAW/phase_a_audio" "ben_${c}.zip" >> "$LA"
done

# EmoV-DB
for f in bea_Angry bea_Neutral sam_Angry sam_Neutral jenie_Angry bea_Sleepy sam_Amused bea_Disgusted; do
    printf "%s\t%s/emov\t%s\n" "$CN/115/${f}.tar.gz" "$RAW/phase_a_audio" "${f}.tar.gz" >> "$LA"
done

log "Phase-A: $(wc -l < "$LA") URLs"

# Phase-B: Wikipedia
> "$LB"
for lang in en zh de fr es ja ru pt it ar hi ko vi th id sv cs pl tr uk he fa bn te nl eu el hu ka ms sw ca no fi da ro bg hr sk lt sl sr lv et af; do
    printf "%s\t%s\t%s\n" "${WIKI}/${lang}wiki/latest/${lang}wiki-latest-pages-articles.xml.bz2" "$RAW/phase_b_text" "wiki_${lang}.xml.bz2" >> "$LB"
done
log "Phase-B: $(wc -l < "$LB") URLs"

# Phase-C: Code tools
> "$LC"
for line in \
    "https://dl.google.com/android/studio/install/2024.2.1.11/android-studio-2024.2.1.11-windows.exe	phase_c_code	android_studio.exe" \
    "https://releases.ubuntu.com/24.04/ubuntu-24.04-desktop-amd64.iso	phase_c_code	ubuntu_24.04.iso" \
    "https://go.dev/dl/go1.22.0.linux-arm64.tar.gz	phase_c_code	go1.22.linux-arm64.tar.gz" \
    "https://cdn.azul.com/zulu/bin/zulu17.48.15-ca-jdk17.0.13-linux_aarch64.tar.gz	phase_c_code	zulu_jdk17_arm64.tar.gz" \
    "https://archive.apache.org/dist/spark/spark-3.5.3-bin-hadoop3.tgz	phase_c_code	spark-3.5.3.tgz" \
    "https://nodejs.org/dist/v20.11.0/node-v20.11.0-linux-arm64.tar.xz	phase_c_code	node-v20.linux-arm64.tar.xz" \
    "https://www.python.org/ftp/python/3.12.2/Python-3.12.2.tgz	phase_c_code	Python-3.12.2.tgz" \
    "https://github.com/llvm/llvm-project/releases/download/llvmorg-18.1.0/clang+llvm-18.1.0-aarch64-linux-gnu.tar.xz	phase_c_code	clang-llvm-18-aarch64.tar.xz" \
    "https://static.rust-lang.org/rustup/dist/aarch64-unknown-linux-gnu/rustup-init	phase_c_code	rustup-init-aarch64" \
    "https://github.com/conda-forge/miniforge/releases/download/24.9.2-0/Miniforge3-Linux-aarch64.sh	phase_c_code	miniforge_arm64.sh" \
    "https://cdimage.debian.org/debian-cd/current/arm64/iso-cd/debian-12.7.0-arm64-netinst.iso	phase_c_code	debian12_arm64_netinst.iso" \
    "https://download.java.net/java/GA/jdk21.0.6/fc1197c228744e71b3bb50d7af426ea5/7/GPL/openjdk-21.0.6_linux-aarch64_bin.tar.gz	phase_c_code	openjdk21_linux_aarch64.tar.gz" \
    "https://download.fedoraproject.org/pub/fedora/linux/releases/41/Everything/aarch64/iso/Fedora-Workstation-netinst-aarch64-41-1.14.iso	phase_c_code	fedora41_workstation.iso"; do
    printf "%s\t%s/%s\t%s\n" $(echo "$line") >> "$LC"
done
log "Phase-C: $(wc -l < "$LC") URLs"

# Phase-D: Dialects (small)
HF="https://hf-mirror.com/datasets"
> "$LD"
printf "%s\t%s\t%s\n" "$HF/CZLC/CantoneseASR/resolve/mainDATA_ROOT/train.tar.gz" "$RAW/phase_d_dialect" "cantonese_asr.tar.gz" >> "$LD"
printf "%s\t%s\t%s\n" "$HF/Common-Voice/common_voice_zh_HK/resolve/main/train.parquet" "$RAW/phase_d_dialect" "commonvoice_hk.parquet" >> "$LD"
printf "%s\t%s\t%s\n" "$HF/ASLP-lab/WenetSpeech-Chuan/resolve/mainDATA_ROOT/train.tar.gz" "$RAW/phase_d_dialect" "wenetspeech_chuan.tar.gz" >> "$LD"
printf "%s\t%s\t%s\n" "$HF/Common-Voice/common_voice_zh_TW/resolve/main/train.parquet" "$RAW/phase_d_dialect" "commonvoice_tw.parquet" >> "$LD"
printf "%s\t%s\t%s\n" "$HF/google/fleurs/resolve/mainDATA_ROOT/zh_CN/train.parquet" "$RAW/phase_d_dialect" "fleurs_zhcn.parquet" >> "$LD"
printf "%s\t%s\t%s\n" "$HF/google/fleurs/resolve/mainDATA_ROOT/zh_HK/train.parquet" "$RAW/phase_d_dialect" "fleurs_zhhk.parquet" >> "$LD"
printf "%s\t%s\t%s\n" "$HF/google/fleurs/resolve/mainDATA_ROOT/zh_TW/train.parquet" "$RAW/phase_d_dialect" "fleurs_zhtw.parquet" >> "$LD"
printf "%s\t%s\t%s\n" "$HF/google/fleurs/resolve/mainDATA_ROOT/yue_Hant/train.parquet" "$RAW/phase_d_dialect" "fleurs_yue.parquet" >> "$LD"
log "Phase-D: $(wc -l < "$LD") URLs"

# Verify format
echo ""
echo "[VERIFY] First 3 lines of Phase-A list:"
head -3 "$LA" | cat -A
echo ""

# Quick test: download ONE file with the corrected format
echo "[TEST] Single file test..."
timeout 15 $ARIA2 $AOPTS -i <(head -1 "$LA") 2>&1 | head -10
echo ""

# Launch all 4 phases
log "LAUNCHING ALL 4 PHASES..."

nohup env LD_LIBRARY_PATH="$LIBDIR" $ARIA2 $AOPTS -i "$LA" \
    --log="$LOGS/aria2_phaseA.log" > "$LOGS/aria2A.out" 2>&1 &
log "Phase-A PID: $!"

nohup env LD_LIBRARY_PATH="$LIBDIR" $ARIA2 $AOPTS -i "$LB" \
    --log="$LOGS/aria2_phaseB.log" > "$LOGS/aria2B.out" 2>&1 &
log "Phase-B PID: $!"

nohup env LD_LIBRARY_PATH="$LIBDIR" $ARIA2 $AOPTS -i "$LC" \
    --log="$LOGS/aria2_phaseC.log" > "$LOGS/aria2C.out" 2>&1 &
log "Phase-C PID: $!"

nohup env LD_LIBRARY_PATH="$LIBDIR" $ARIA2 $AOPTS -i "$LD" \
    --log="$LOGS/aria2_phaseD.log" > "$LOGS/aria2D.out" 2>&1 &
log "Phase-D PID: $!"

sleep 25

echo ""
echo "========== STATUS =========="
ps aux | grep "$ARIA2" | grep -v grep | grep -v 7748 || echo "(checking)"
echo ""

TOTAL=0; fc=0
for f in $(find "$RAW" -type f 2>/dev/null); do sz=$(stat -c%s "$f" 2>/dev/null || echo 0); TOTAL=$((TOTAL+sz)); fc=$((fc+1)); done
echo "Total: $((TOTAL/1048576)) MB ($((TOTAL/1073741824)) GB) in $fc files"
echo ""

du -sh "$RAW"/phase_* 2>/dev/null
echo ""

find "$RAW" -type f -size +10485760 -mmin -5 2>/dev/null | while IFS= read -r f; do
    sz=$(stat -c%s "$f")
    printf "%10d MB  %s\n" $((sz/1048576)) "$(echo $f | sed "s|$RAW/||")"
done | sort -rn | head -15 || echo "(waiting...)"

df -h NAS_VOLUME | tail -1
'''

b64_script = base64.b64encode(SCRIPT.encode('utf-8')).decode('ascii')
out, err = run(f'echo "{b64_script}" | base64 -d | bash', 180)
print(out)

client.close()
print('\n[+] Done')