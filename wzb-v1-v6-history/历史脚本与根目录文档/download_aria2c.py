#!/usr/bin/env python3
"""
============================================================
  v4.2-Infinite 2TB 数据集下载 - ARIA2C 多线程版
  使用 NAS 内置 aria2c (-x16 -s16 多线程加速)
============================================================
"""
import paramiko
import base64

NAS_HOST = 'REDACTED_NAS_HOST'
NAS_USER = 'REDACTED_USER'
NAS_PASS = 'REDACTED_PASSWORD'
ARIA2 = 'NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c'

def connect():
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(NAS_HOST, port=22, username=NAS_USER, password=NAS_PASS, timeout=20)
    return c

def run(c, cmd, t=180):
    s, o, e = c.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

SCRIPT = r'''#!/bin/bash
set -e
D="$1"; L="$2"
ARIA2='NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c'
mkdir -p "$D/phase_a_audio" "$D/phase_b_text" "$D/phase_c_code" \
     "$D/phase_d_dialect" "$L"
LOG="$L/aria2_download.log"

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
log "========== ARIA2C MULTI-THREAD 2TB DOWNLOAD =========="
log "Start: $(date)"
log "aria2c: $ARIA2 ($($ARIA2 --version | head -1))"

CN="https://openslr.magicdatatech.com/resources"
WIKI="https://dumps.wikimedia.org"
HF="https://hf-mirror.com/datasets"

# Kill all old downloads
pkill -9 -f 'curl.*-o' 2>/dev/null || true
pkill -9 -f 'download_v42\|download_fixed' 2>/dev/null || true
sleep 2
log "Old processes killed"

# ============================================================
#  Generate download list files for aria2c
# ============================================================
LIST_A="$D/../download_list_a.txt"
LIST_B="$D/../download_list_b.txt"
LIST_C="$D/../download_list_c.txt"
LIST_D="$D/../download_list_d.txt"

# --- Phase A: Audio (largest files first) ---
log "[GEN] Generating Phase-A list..."
cat > "$LIST_A" << 'ENDOFLIST'
# A1: LibriSpeech (SLR12)
$CN/12/train-clean-100.tar.gz  dir=$D/phase_a_audio out=librispeech_train_clean_100.tar.gz
$CN/12/train-clean-360.tar.gz  dir=$D/phase_a_audio out=librispeech_train_clean_360.tar.gz
$CN/12/train-other-500.tar.gz   dir=$D/phase_a_audio out=librispeech_train_other_500.tar.gz
$CN/12/dev-clean.tar.gz         dir=$D/phase_a_audio out=librispeech_dev_clean.tar.gz
$CN/12/test-clean.tar.gz        dir=$D/phase_a_audio out=librispeech_test_clean.tar.gz
$CN/12/dev-other.tar.gz         dir=$D/phase_a_audio out=librispeech_dev_other.tar.gz
$CN/12/test-other.tar.gz        dir=$D/phase_a_audio out=librispeech_test_other.tar.gz
# A1: LibriTTS (SLR60)
$CN/60/train-clean-100.tar.gz  dir=$D/phase_a_audio out=libritts_tc100.tar.gz
$CN/60/train-clean-360.tar.gz  dir=$D/phase_a_audio out=libritts_tc360.tar.gz
$CN/60/train-other-500.tar.gz   dir=$D/phase_a_audio out=libritts_to500.tar.gz
$CN/60/dev-clean.tar.gz         dir=$D/phase_a_audio out=libritts_dev_clean.tar.gz
$CN/60/dev-other.tar.gz         dir=$D/phase_a_audio out=libritts_dev_other.tar.gz
$CN/60/test-clean.tar.gz        dir=$D/phase_a_audio out=libritts_test_clean.tar.gz
$CN/60/test-other.tar.gz        dir=$D/phase_a_audio out=libritts_test_other.tar.gz
# A2: Chinese Speech
$CN/33/data_aishell.tgz                          dir=$D/phase_a_audio out=aishell1.tgz
$CN/93/data_aishell3.tgz                         dir=$D/phase_a_audio out=aishell3.tgz
$CN/111/train_L.tar.gz                           dir=$D/phase_a_audio out=aishell4_train_L.tar.gz
$CN/111/train_M.tar.gz                           dir=$D/phase_a_audio out=aishell4_train_M.tar.gz
$CN/111/train_S.tar.gz                           dir=$D/phase_a_audio out=aishell4_train_S.tar.gz
$CN/111/test.tar.gz                              dir=$D/phase_a_audio out=aishell4_test.tar.gz
$CN/18/data_thchs30.tgz                          dir=$D/phase_a_audio out=thchs30.tgz
$CN/18/test-noise.tgz                            dir=$D/phase_a_audio out=thchs30_noise.tar.gz
$CN/38/ST-CMDS-20170001_1-OS.tar.gz              dir=$D/phase_a_audio out=freest_chinese.tar.gz
$CN/47/primewords_md_2018_set1.tar.gz             dir=$D/phase_a_audio out=primewords_chinese.tar.gz
$CN/87/mobvoi_hotword_dataset.tgz                dir=$D/phase_a_audio out=mobvoi_hotwords.tgz
$CN/82/cn-celeb_v2.tar.gz                        dir=$D/phase_a_audio out=cn_celeb_v2.tar.gz
$CN/68/train_set.tar.gz                          dir=$D/phase_a_audio out=magicdata_read_train.tar.gz
$CN/68/dev_set.tar.gz                            dir=$D/phase_a_audio out=magicdata_read_dev.tar.gz
$CN/68/test_set.tar.gz                           dir=$D/phase_a_audio out=magicdata_read_test.tar.gz
# A3: TTS High Quality
$CN/109/hi_fi_tts_v0.tar.gz                      dir=$D/phase_a_audio out=hifi_tts_v0.tar.gz
$CN/39/LDC2006S37.tar.gz                         dir=$D/phase_a_audio out=cmu_arctic.tgz
$CN/95/thorsten-de_v02.tgz                       dir=$D/phase_a_audio out=thorsten_de_tts.tgz
# A4: Multilingual
$CN/40/zeroth_korean.tar.gz                     dir=$D/phase_a_audio out=korean_zeroth.tar.gz
$CN/96/ruls_data.tar.gz                          dir=$D/phase_a_audio out=ruls_russian.tar.gz
$CN/114/golos_opus.tar.gz                        dir=$D/phase_a_audio out=golos_opus.tar.gz
$CN/114/kenlms.tar.gz                            dir=$D/phase_a_audio out=golos_kenlms.tar.gz
$CN/108/AR.tgz                                   dir=$D/phase_a_audio out=mediaspeech_AR.tgz
$CN/108/ES.tgz                                   dir=$D/phase_a_audio out=mediaspeech_ES.tgz
$CN/108/FR.tgz                                   dir=$D/phase_a_audio out=mediaspeech_FR.tgz
$CN/108/TR.tgz                                   dir=$D/phase_a_audio out=mediaspeech_TR.tgz
$CN/67/tedx_spanish_corpus.tgz                   dir=$D/phase_a_audio out=tedx_spanish.tar.gz
$CN/97/KoreanReadSpeechCorpus.tar.gz             dir=$D/phase_a_audio out=deeply_korean.tar.gz
$CN/113/sound.tgz                                dir=$D/phase_a_audio out=seoul_corpus_sound.tgz
$CN/58/pansori-tedxkr-corpus-1.0.tar.gz          dir=$D/phase_a_audio out=pansori_tedxkr.tar.gz
# A5: VoxForge Javanese (16 parts)
$CN/35/asr_javanese_0.zip   dir=$D/phase_a_audio/voxforge out=jav_0.zip
$CN/35/asr_javanese_1.zip   dir=$D/phase_a_audio/voxforge out=jav_1.zip
$CN/35/asr_javanese_2.zip   dir=$D/phase_a_audio/voxforge out=jav_2.zip
$CN/35/asr_javanese_3.zip   dir=$D/phase_a_audio/voxforge out=jav_3.zip
$CN/35/asr_javanese_4.zip   dir=$D/phase_a_audio/voxforge out=jav_4.zip
$CN/35/asr_javanese_5.zip   dir=$D/phase_a_audio/voxforge out=jav_5.zip
$CN/35/asr_javanese_6.zip   dir=$D/phase_a_audio/voxforge out=jav_6.zip
$CN/35/asr_javanese_7.zip   dir=$D/phase_a_audio/voxforge out=jav_7.zip
$CN/35/asr_javanese_8.zip   dir=$D/phase_a_audio/voxforge out=jav_8.zip
$CN/35/asr_javanese_9.zip   dir=$D/phase_a_audio/voxforge out=jav_9.zip
$CN/35/asr_javanese_a.zip   dir=$D/phase_a_audio/voxforge out=jav_a.zip
$CN/35/asr_javanese_b.zip   dir=$D/phase_a_audio/voxforge out=jav_b.zip
$CN/35/asr_javanese_c.zip   dir=$D/phase_a_audio/voxforge out=jav_c.zip
$CN/35/asr_javanese_d.zip   dir=$D/phase_a_audio/voxforge out=jav_d.zip
$CN/35/asr_javanese_e.zip   dir=$D/phase_a_audio/voxforge out=jav_e.zip
$CN/35/asr_javanese_f.zip   dir=$D/phase_a_audio/voxforge out=jav_f.zip
# A5: VoxForge Bengali (16 parts)
$CN/53/asr_bengali_0.zip    dir=$D/phase_a_audio/voxforge out=ben_0.zip
$CN/53/asr_bengali_1.zip    dir=$D/phase_a_audio/voxforge out=ben_1.zip
$CN/53/asr_bengali_2.zip    dir=$D/phase_a_audio/voxforge out=ben_2.zip
$CN/53/asr_bengali_3.zip    dir=$D/phase_a_audio/voxforge out=ben_3.zip
$CN/53/asr_bengali_4.zip    dir=$D/phase_a_audio/voxforge out=ben_4.zip
$CN/53/asr_bengali_5.zip    dir=$D/phase_a_audio/voxforge out=ben_5.zip
$CN/53/asr_bengali_6.zip    dir=$D/phase_a_audio/voxforge out=ben_6.zip
$CN/53/asr_bengali_7.zip    dir=$D/phase_a_audio/voxforge out=ben_7.zip
$CN/53/asr_bengali_8.zip    dir=$D/phase_a_audio/voxforge out=ben_8.zip
$CN/53/asr_bengali_9.zip    dir=$D/phase_a_audio/voxforge out=ben_9.zip
$CN/53/asr_bengali_a.zip    dir=$D/phase_a_audio/voxforge out=ben_a.zip
$CN/53/asr_bengali_b.zip    dir=$D/phase_a_audio/voxforge out=ben_b.zip
$CN/53/asr_bengali_c.zip    dir=$D/phase_a_audio/voxforge out=ben_c.zip
$CN/53/asr_bengali_d.zip    dir=$D/phase_a_audio/voxforge out=ben_d.zip
$CN/53/asr_bengali_e.zip    dir=$D/phase_a_audio/voxforge out=ben_e.zip
$CN/53/asr_bengali_f.zip    dir=$D/phase_a_audio/voxforge out=ben_f.zip
# A6: Noise / Audio
$CN/17/musan.tar.gz                              dir=$D/phase_a_audio out=musan.tar.gz
$CN/13/RWCP.tar.gz                               dir=$D/phase_a_audio out=RWCP_sound_scene.tar.gz
https://github.com/karoldvl/ESC-50/archive/master.zip  dir=$D/phase_a_audio out=esc50.zip
ENDOFLIST

# Fix the list: replace $CN and $D with actual values
sed -i "s|\$CN|$CN|g; s|\$D|$D|g" "$LIST_A"

# Add EmoV-DB emotional speech files
cat >> "$LIST_A" << EOF
$CN/115/bea_Angry.tar.gz     dir=$D/phase_a_audio/emov out=bea_Angry.tar.gz
$CN/115/bea_Neutral.tar.gz    dir=$D/phase_a_audio/emov out=bea_Neutral.tar.gz
$CN/115/sam_Angry.tar.gz     dir=$D/phase_a_audio/emov out=sam_Angry.tar.gz
$CN/115/sam_Neutral.tar.gz    dir=$D/phase_a_audio/emov out=sam_Neutral.tar.gz
$CN/115/jenie_Angry.tar.gz   dir=$D/phase_a_audio/emov out=jenie_Angry.tar.gz
$CN/115/bea_Sleepy.tar.gz     dir=$D/phase_a_audio/emov out=bea_Sleepy.tar.gz
$CN/115/sam_Amused.tar.gz     dir=$D/phase_a_audio/emov out=sam_Amused.tar.gz
$CN/115/bea_Disgusted.tar.gz  dir=$D/phase_a_audio/emov out=bea_Disgusted.tar.gz
EOF
sed -i "s|\$CN|$CN|g; s|\$D|$D|g" "$LIST_A"

log "Phase-A list: $(wc -l < "$LIST_A") lines"

# --- Phase B: Wikipedia + Text ---
log "[GEN] Generating Phase-B list..."
cat > "$LIST_B" << ENDOFB
$WIKI/enwiki/latest/enwiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_en.xml.bz2
$WIKI/zhwiki/latest/zhwiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_zh.xml.bz2
$WIKI/dewiki/latest/dewiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_de.xml.bz2
$WIKI/frwiki/latest/frwiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_fr.xml.bz2
$WIKI/eswiki/latest/eswiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_es.xml.bz2
$WIKI/jawiki/latest/jawiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_ja.xml.bz2
$WIKI/ruwiki/latest/ruwiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_ru.xml.bz2
$WIKI/ptwiki/latest/ptwiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_pt.xml.bz2
$WIKI/itwiki/latest/itwiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_it.xml.bz2
$WIKI/arwiki/latest/arwiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_ar.xml.bz2
$WIKI/hiwiki/latest/hiwiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_hi.xml.bz2
$WIKI/kowiki/latest/kowiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_ko.xml.bz2
$WIKI/viwiki/latest/viwiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_vi.xml.bz2
$WIKI/thwiki/latest/thwiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_th.xml.bz2
$WIKI/idwiki/latest/idwiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_id.xml.bz2
$WIKI/svwiki/latest/svwiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_sv.xml.bz2
$WIKI/cswiki/latest/cswiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_cs.xml.bz2
$WIKI/plwiki/latest/plwiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_pl.xml.bz2
$WIKI/trwiki/latest/trwiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_tr.xml.bz2
$WIKI/ukwiki/latest/ukwiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_uk.xml.bz2
$WIKI/hewiki/latest/hewiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_he.xml.bz2
$WIKI/fawiki/latest/fawiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_fa.xml.bz2
$WIKI/bnwiki/latest/bnwiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_bn.xml.bz2
$WIKI/tewiki/latest/tewiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_te.xml.bz2
$WIKI/nlwiki/latest/nlwiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_nl.xml.bz2
$WIKI/euwiki/latest/euwiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_eu.xml.bz2
$WIKI/elwiki/latest/elwiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_el.xml.bz2
$WIKI/huwiki/latest/huwiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_hu.xml.bz2
$WIKI/kawiki/latest/kawiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_ka.xml.bz2
$WIKI/mswiki/latest/mswiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_ms.xml.bz2
$WIKI/swwiki/latest/swwiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_sw.xml.bz2
$WIKI/cawiki/latest/cawiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_ca.xml.bz2
$WIKI/nowiki/latest/nowiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_no.xml.bz2
$WIKI/fiwiki/latest/fiwiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_fi.xml.bz2
$WIKI/dawiki/latest/dawiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_da.xml.bz2
$WIKI/rowiki/latest/rowiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_ro.xml.bz2
$WIKI/bgwiki/latest/bgwiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_bg.xml.bz2
$WIKI/hrwiki/latest/hrwiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_hr.xml.bz2
$WIKI/skwiki/latest/skwiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_sk.xml.bz2
$WIKI/ltwiki/latest/ltwiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_lt.xml.bz2
$WIKI/slwiki/latest/slwiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_sl.xml.bz2
$WIKI/srwiki/latest/srwiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_sr.xml.bz2
$WIKI/lvwiki/latest/lvwiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_lv.xml.bz2
$WIKI/etwiki/latest/etwiki-latest-pages-articles.xml.bz2  dir=$D/phase_b_text out=wiki_et.xml.bz2
ENDOFB
sed -i "s|\$WIKI|$WIKI|g; s|\$D|$D|g" "$LIST_B"
log "Phase-B list: $(wc -l < "$LIST_B") lines"

# --- Phase C: Code + Large Tools ---
log "[GEN] Generating Phase-C list..."
cat > "$LIST_C" << ENDOFC
https://dl.google.com/android/studio/install/2024.2.1.11/android-studio-2024.2.1.11-windows.exe  dir=$D/phase_c_code out=android_studio.exe
https://releases.ubuntu.com/24.04/ubuntu-24.04-desktop-amd64.iso  dir=$D/phase_c_code out=ubuntu_24.04.iso
https://go.dev/dl/go1.22.0.linux-arm64.tar.gz  dir=$D/phase_c_code out=go1.22.linux-arm64.tar.gz
https://cdn.azul.com/zulu/bin/zulu17.48.15-ca-jdk17.0.13-linux_aarch64.tar.gz  dir=$D/phase_c_code out=zulu_jdk17_arm64.tar.gz
https://archive.apache.org/dist/spark/spark-3.5.3-bin-hadoop3.tgz  dir=$D/phase_c_code out=spark-3.5.3.tgz
https://nodejs.org/dist/v20.11.0/node-v20.11.0-linux-arm64.tar.xz  dir=$D/phase_c_code out=node-v20.linux-arm64.tar.xz
https://www.python.org/ftp/python/3.12.2/Python-3.12.2.tgz  dir=$D/phase_c_code out=Python-3.12.2.tgz
https://github.com/llvm/llvm-project/releases/download/llvmorg-18.1.0/clang+llvm-18.1.0-aarch64-linux-gnu.tar.xz  dir=$D/phase_c_code out=clang-llvm-18-aarch64.tar.xz
https://static.rust-lang.org/rustup/dist/aarch64-unknown-linux-gnu/rustup-init  dir=$D/phase_c_code out=rustup-init-aarch64
https://github.com/conda-forge/miniforge/releases/download/24.9.2-0/Miniforge3-Linux-aarch64.sh  dir=$D/phase_c_code out=miniforge_arm64.sh
https://cdimage.debian.org/debian-cd/current/arm64/iso-cd/debian-12.7.0-arm64-netinst.iso  dir=$D/phase_c_code out=debian12_arm64_netinst.iso
https://download.java.net/java/GA/jdk21.0.6/fc1197c228744e71b3bb50d7af426ea5/7/GPL/openjdk-21.0.6_linux-aarch64_bin.tar.gz  dir=$D/phase_c_code out=openjdk21_linux_aarch64.tar.gz
https://download.fedoraproject.org/pub/fedora/linux/releases/41/Everything/aarch64/iso/Fedora-Workstation-netinst-aarch64-41-1.14.iso  dir=$D/phase_c_code out=fedora41_workstation.iso
ENDOFC
sed -i "s|\$D|$D|g" "$LIST_C"
log "Phase-C list: $(wc -l < "$LIST_C") lines"

# --- Phase D: Dialects (small) ---
log "[GEN] Generating Phase-D list..."
cat > "$LIST_D" << ENDOFD
$HF/CZLC/ CantoneseASR/resolve/mainDATA_ROOT/train.tar.gz  dir=$D/phase_d_dialect out=cantonese_asr.tar.gz
$HF/Common-Voice/common_voice_zh_HK/resolve/main/train.parquet  dir=$D/phase_d_dialect out=commonvoice_hk.parquet
$HF/ASLP-lab/WenetSpeech-Chuan/resolve/mainDATA_ROOT/train.tar.gz  dir=$D/phase_d_dialect out=wenetspeech_chuan.tar.gz
$HF/Common-Voice/common_voice_zh_TW/resolve/main/train.parquet  dir=$D/phase_d_dialect out=commonvoice_tw.parquet
$HF/google/fleurs/resolve/mainDATA_ROOT/zh_CN/train.parquet  dir=$D/phase_d_dialect out=fleurs_zhcn.parquet
$HF/google/fleurs/resolve/mainDATA_ROOT/zh_HK/train.parquet  dir=$D/phase_d_dialect out=fleurs_zhhk.parquet
$HF/google/fleurs/resolve/mainDATA_ROOT/zh_TW/train.parquet  dir=$D/phase_d_dialect out=fleurs_zhtw.parquet
$HF/google/fleurs/resolve/mainDATA_ROOT/yue_Hant/train.parquet  dir=$D/phase_d_dialect out=fleurs_yue.parquet
ENDOFD
sed -i "s|\$HF|$HF|g; s|\$D|$D|g" "$LIST_D"
log "Phase-D list: $(wc -l < "$LIST_D") lines"


# ============================================================
#  LAUNCH ARIA2C with MAXIMUM MULTI-THREADING
# ============================================================
log ""
log "=== LAUNCHING ARIA2C DOWNLOADS ==="
log "Time: $(date)"

COMMON_OPTS="--check-certificate=false \
    --max-tries=5 --retry-wait=3 \
    --timeout=120 --connect-timeout=30 \
    --max-concurrent-downloads=10 \
    --split=16 --min-split-size=1M \
    --max-connection-per-server=16 \
    --continue=true \
    --allow-overwrite=true \
    --auto-file-renaming=false \
    --summary-interval=10 \
    --log-level=warn \
    --console-log-level=warn"

# Launch Phase-A (Audio) - MAIN PRIORITY
log "[LAUNCH] Phase-A Audio (aria2c)..."
nohup $ARIA2 $COMMON_OPTS \
    -i "$LIST_A" \
    -d "$D/phase_a_audio" \
    --log="$L/aria2_phaseA.log" \
    > "$L/aria2A_output.log" 2>&1 &
PID_A=$!
log "Phase-A PID: $PID_A"

# Launch Phase-B (Wikipedia) - SECONDARY
log "[LAUNCH] Phase-B Text (aria2c)..."
nohup $ARIA2 $COMMON_OPTS \
    -i "$LIST_B" \
    -d "$D/phase_b_text" \
    --log="$L/aria2_phaseB.log" \
    > "$L/aria2B_output.log" 2>&1 &
PID_B=$!
log "Phase-B PID: $PID_B"

# Launch Phase-C (Code) - THIRD
log "[LAUNCH] Phase-C Code (aria2c)..."
nohup $ARIA2 $COMMON_OPTS \
    -i "$LIST_C" \
    -d "$D/phase_c_code" \
    --log="$L/aria2_phaseC.log" \
    > "$L/aria2C_output.log" 2>&1 &
PID_C=$!
log "Phase-C PID: $PID_C"

# Launch Phase-D (Dialects) - FOURTH
log "[LAUNCH] Phase-D Dialects (aria2c)..."
nohup $ARIA2 $COMMON_OPTS \
    -i "$LIST_D" \
    -d "$D/phase_d_dialect" \
    --log="$L/aria2_phaseD.log" \
    > "$L/aria2D_output.log" 2>&1 &
PID_D=$!
log "Phase-D PID: $PID_D"

sleep 15

echo ""
echo "========== ARIA2C ALL LAUNCHED =========="
echo "Phase-A (Audio):  PID=$PID_A"
echo "Phase-B (Text):   PID=$PID_B"
echo "Phase-C (Code):   PID=$PID_C"
echo "Phase-D (Dialect): PID=$PID_D"
echo ""
echo "Total aria2c processes: $(ps aux | grep aria2c | grep -v grep | wc -l)"
echo ""
echo "--- Disk ---"
df -h NAS_VOLUME | tail -1
echo ""
echo "--- Dir sizes after 15s ---"
du -sh "$D"/phase_* 2>/dev/null
echo ""
echo "--- Active downloads check ---"
find "$D" -type f -size +1048576 -mmin -2 2>/dev/null | while IFS= read -r f; do
    sz=$(stat -c%s "$f")
    printf "%10d KB  %s\n" $((sz/1024)) "$(echo $f | sed "s|$D/||")"
done | sort -rn | head -15 || echo "(checking...)"

echo "ARIA2C_ALL_STARTED_$(date +%Y%m%d_%H%M%S)" > "$L/.aria2c_all_started"
'''

print("[+] Generating aria2c script...")
client = connect()

b64_script = base64.b64encode(SCRIPT.encode('utf-8')).decode('ascii')

launch = f'''
SD=$(find NAS_VOLUME -name "00_setup_nas.sh" -type f 2>/dev/null | head -1 | xargs dirname 2>/dev/null)
DD=$(dirname "$SD")
RAW="$DD/raw"
LOGS="$DD/logs"

echo "{b64_script}" | base64 -d > "$SD/download_aria2c.sh"
chmod +x "$SD/download_aria2c.sh"
echo "Script: $(wc -l < "$SD/download_aria2c.sh") lines"

bash "$SD/download_aria2c.sh" "$RAW" "$LOGS"
'''

b64_launch = base64.b64encode(launch.encode('utf-8')).decode('ascii')
out, err = run(client, f'echo "{b64_launch}" | base64 -d | bash', 180)

print(out)
if err:
    print('STDERR:', err[:500])

client.close()
print('\n[+] ARIA2C MULTI-THREAD DOWNLOAD LAUNCHED!')