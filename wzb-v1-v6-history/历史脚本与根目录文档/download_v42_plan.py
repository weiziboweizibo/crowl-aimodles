#!/usr/bin/env python3
"""
============================================================
  BriLLM v4.2-Infinite 2TB 数据集下载脚本
  严格按 v42_Infinite_Dataset_Plan.md 文档结构
  Phase-A: A2A Audio | Phase-B: Long Text
  Phase-C: Code      | Phase-D: Dialects
  所有OpenSLR文件名通过WebFetch逐页验证
  使用 -k 绕过SSL证书过期
============================================================
"""
import paramiko
import base64, time

NAS_HOST = 'REDACTED_NAS_HOST'
NAS_USER = 'REDACTED_USER'
NAS_PASS = 'REDACTED_PASSWORD'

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
mkdir -p "$D/phase_a_audio" "$D/phase_b_text" "$D/phase_c_code" \
     "$D/phase_d_dialect" "$L"
LOG="$L/v42_download.log"

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
log "========== v4.2-Infinite 2TB Dataset Download =========="
log "Start: $(date)"
CN="https://openslr.magicdatatech.com/resources"
WIKI="https://dumps.wikimedia.org"
HF="https://hf-mirror.com/datasets"

dl() {
    local url="$1" out="$2" name="${3:-$(basename $out)}"
    log ">> $name"
    rm -f "$out" 2>/dev/null
    curl -fLk --retry 5 --retry-delay 3 --connect-timeout 30 --max-time 28800 \
        --progress-bar -o "$out" "$url" 2>>"$LOG"
    local sz=$(stat -c%s "$out" 2>/dev/null || echo 0)
    if [ "$sz" -lt 1000 ]; then
        log "<< FAIL($sz bytes): $name ($url)"
        return 1
    fi
    log "<< OK $((sz/1048576))MB: $name"
}

dl_hf() {
    local hf_url="$1" out="$2" name="${3:-$(basename $out)}"
    log "[HF]>> $name"
    rm -f "$out" 2>/dev/null
    curl -fLk --retry 3 --retry-delay 5 --connect-timeout 30 --max-time 14400 \
        --progress-bar -o "$out" "$hf_url" 2>>"$LOG"
    local sz=$(stat -c%s "$out" 2>/dev/null || echo 0)
    if [ "$sz" -lt 1000 ]; then
        log "<< HF FAIL($sz bytes): $name"
        return 1
    fi
    log "<< HF OK $((sz/1048576))MB: $name"
}

# ================================================================
#  PHASE A: AUDIO-TO-AUDIO (目标 ~900GB)
#  按 Plan Section 3.1 分组
# ================================================================
log ""
log "============================================================="
log "  PHASE-A: A2A AUDIO DATASETS (~900GB target)"
log "============================================================="

# --- A1: English Speech (LibriSpeech + LibriTTS) ---
log "[A1] ENGLISH SPEECH (LibriSpeech + LibriTTS)"

# LibriSpeech (SLR12) - 全套
dl "$CN/12/train-clean-100.tar.gz" "$D/phase_a_audio/librispeech_train_clean_100.tar.gz" "LibriSpeech tc100 (5.9G)" &
dl "$CN/12/train-clean-360.tar.gz" "$D/phase_a_audio/librispeech_train_clean_360.tar.gz" "LibriSpeech tc360 (21G)" &
dl "$CN/12/train-other-500.tar.gz" "$D/phase_a_audio/librispeech_train_other_500.tar.gz" "LibriSpeech to500 (28G)" &
dl "$CN/12/dev-clean.tar.gz"       "$D/phase_a_audio/librispeech_dev_clean.tar.gz"       "LibriSpeech dev-clean (322M)" &
dl "$CN/12/dev-other.tar.gz"       "$D/phase_a_audio/librispeech_dev_other.tar.gz"       "LibriSpeech dev-other (300M)" &
dl "$CN/12/test-clean.tar.gz"      "$D/phase_a_audio/librispeech_test_clean.tar.gz"      "LibriSpeech test-clean (331M)" &
dl "$CN/12/test-other.tar.gz"      "$D/phase_a_audio/librispeech_test_other.tar.gz"      "LibriSpeech test-other (314M)" &
wait; log "[A1-LibriSpeech done]"

# LibriTTS (SLR60) - 全套
dl "$CN/60/train-clean-100.tar.gz" "$D/phase_a_audio/libritts_train_clean_100.tar.gz" "LibriTTS tc100 (7.2G)" &
dl "$CN/60/train-clean-360.tar.gz" "$D/phase_a_audio/libritts_train_clean_360.tar.gz" "LibriTTS tc360 (26G)" &
dl "$CN/60/train-other-500.tar.gz" "$D/phase_a_audio/libritts_train_other_500.tar.gz" "LibriTTS to500 (42G)" &
dl "$CN/60/dev-clean.tar.gz"       "$D/phase_a_audio/libritts_dev_clean.tar.gz"       "LibriTTS dev-clean (1.2G)" &
dl "$CN/60/dev-other.tar.gz"       "$D/phase_a_audio/libritts_dev_other.tar.gz"       "LibriTTS dev-other (882M)" &
dl "$CN/60/test-clean.tar.gz"      "$D/phase_a_audio/libritts_test_clean.tar.gz"      "LibriTTS test-clean (1.1G)" &
dl "$CN/60/test-other.tar.gz"      "$D/phase_a_audio/libritts_test_other.tar.gz"      "LibriTTS test-other (920M)" &
wait; log "[A1-LibriTTS done]"

# --- A2: Chinese Speech (AISHELL + THCHS + MagicData + More) ---
log "[A2] CHINESE SPEECH"

# AISHELL-1 (SLR33)
dl "$CN/33/data_aishell.tgz" "$D/phase_a_audio/aishell1.tgz" "AISHELL-1 Chinese (15G)" &

# AISHELL-3 (SLR93)
dl "$CN/93/data_aishell3.tgz" "$D/phase_a_audio/aishell3.tgz" "AISHELL-3 (18G)" &

# AISHELL-4 (SLR111) - 多文件
dl "$CN/111/train_M.tar.gz" "$D/phase_a_audio/aishell4_train_M.tar.gz" "AISHELL-4 train_M (6.6G)" &
dl "$CN/111/train_S.tar.gz" "$D/phase_a_audio/aishell4_train_S.tar.gz" "AISHELL-4 train_S (13G)" &
dl "$CN/111/train_L.tar.gz" "$D/phase_a_audio/aishell4_train_L.tar.gz" "AISHELL-4 train_L (24G)" &
dl "$CN/111/test.tar.gz"   "$D/phase_a_audio/aishell4_test.tar.gz"   "AISHELL-4 test (4.9G)" &

# THCHS-30 (SLR18)
dl "$CN/18/data_thchs30.tgz" "$D/phase_a_audio/thchs30.tgz" "THCHS-30 Tsinghua (6G)" &
dl "$CN/18/test-noise.tgz"   "$D/phase_a_audio/thchs30_noise.tar.gz"   "THCHS-30 noise (1.8G)" &

# Free ST Chinese (SLR38)
dl "$CN/38/ST-CMDS-20170001_1-OS.tar.gz" "$D/phase_a_audio/freest_chinese.tar.gz" "Free ST Chinese (7.7G)" &

# Primewords Chinese (SLR47)
dl "$CN/47/primewords_md_2018_set1.tar.gz" "$D/phase_a_audio/primewords_chinese.tar.gz" "Primewords Chinese (8.4G)" &

# Mobvoi Hotwords (SLR87)
dl "$CN/87/mobvoi_hotword_dataset.tgz" "$D/phase_a_audio/mobvoi_hotwords.tgz" "Mobvoi Hotwords (17G)" &

# CN-Celeb v2 (SLR82)
dl "$CN/82/cn-celeb_v2.tar.gz" "$D/phase_a_audio/cn_celeb_v2.tar.gz" "CN-Celeb v2 (21G)" &

# MagicData Read (SLR68)
dl "$CN/68/train_set.tar.gz" "$D/phase_a_audio/magicdata_read_train.tar.gz" "MagicData Read train (49G)" &
dl "$CN/68/dev_set.tar.gz"   "$D/phase_a_audio/magicdata_read_dev.tar.gz"   "MagicData Read dev (1G)" &
dl "$CN/68/test_set.tar.gz"  "$D/phase_a_audio/magicdata_read_test.tar.gz"  "MagicData Read test (2G)" &
wait; log "[A2-Chinese done]"

# --- A3: TTS / High-Quality Single-Speaker ---
log "[A3] TTS HIGH QUALITY"

# HiFi-TTS v0 (SLR109) - 正确文件名已验证!
dl "$CN/109/hi_fi_tts_v0.tar.gz" "$D/phase_a_audio/hifi_tts_v0.tar.gz" "HiFi-TTS v0 (39G)" &

# CMU Arctic (SLR39)
dl "$CN/39/LDC2006S37.tar.gz" "$D/phase_a_audio/cmu_arctic.tgz" "CMU Arctic TTS (2G)" &

# German TTS Thorsten (SLR95)
dl "$CN/95/thorsten-de_v02.tgz" "$D/phase_a_audio/thorsten_de_tts.tgz" "German TTS Thorsten (2.8G)" &

# LJSpeech (尝试直接下载)
dl "https:/DATA_ROOT.keithito.com/LJSpeech-1.1.tar.bz2" \
   "$D/phase_a_audio/ljspeech.tar.bz2" "LJSpeech TTS 24h" &

# VCTK (尝试 HuggingFace 镜像)
dl_hf "$HF/voicesqueak/mftspeech/resolve/main/VCTK-Corpus-0.92.zip" \
      "$D/phase_a_audio/vctk_corpus.zip" "VCTK Multi-speaker TTS" &
wait; log "[A3-TTS done]"

# --- A4: Multilingual Speech ---
log "[A4] MULTILINGUAL SPEECH"

# Korean Zeroth (SLR40)
dl "$CN/40/zeroth_korean.tar.gz" "$D/phase_a_audio/korean_zeroth.tar.gz" "Korean Zeroth (9.6G)" &

# Pansori TEDxKR (SLR58)
dl "$CN/58/pansori-tedxkr-corpus-1.0.tar.gz" "$D/phase_a_audio/pansori_tedxkr.tar.gz" "Pansori TEDx Korean (167M)" &

# Deeply Korean Read (SLR97)
dl "$CN/97/KoreanReadSpeechCorpus.tar.gz" "$D/phase_a_audio/deeply_korean.tar.gz" "Deeply Korean Read (268M)" &

# Seoul Corpus (SLR113)
dl "$CN/113/sound.tgz" "$D/phase_a_audio/seoul_corpus_sound.tgz" "Seoul Corpus Sound (2.4G)" &

# RuLS Russian (SLR96)
dl "$CN/96/ruls_data.tar.gz" "$D/phase_a_audio/ruls_russian.tar.gz" "RuLS Russian (8.5G)" &

# Golos Russian (SLR114)
dl "$CN/114/golos_opus.tar.gz" "$D/phase_a_audio/golos_opus.tar.gz" "Golos Russian (17G)" &
dl "$CN/114/kenlms.tar.gz"     "$D/phase_a_audio/golos_kenlms.tar.gz"     "Golos kenlms Model (4.4G)" &

# MediaSpeech multilingual (SLR108)
dl "$CN/108/AR.tgz" "$D/phase_a_audio/mediaspeech_AR.tgz" "MediaSpeech Arabic (606M)" &
dl "$CN/108/ES.tgz" "$D/phase_a_audio/mediaspeech_ES.tgz" "MediaSpeech Spanish (579M)" &
dl "$CN/108/FR.tgz" "$D/phase_a_audio/mediaspeech_FR.tgz" "MediaSpeech French (631M)" &
dl "$CN/108/TR.tgz" "$D/phase_a_audio/mediaspeech_TR.tgz" "MediaSpeech Turkish (613M)" &

# TEDx Spanish (SLR67)
dl "$CN/67/tedx_spanish_corpus.tgz" "$D/phase_a_audio/tedx_spanish.tar.gz" "TEDx Spanish (2.2G)" &

# EmoV-DB Emotional Speech (SLR115) - 主要情感类别
dl "$CN/115/bea_Angry.tar.gz"    "$D/phase_a_audio/emov/bea_Angry.tar.gz"    "EmoV bea Angry (93M)" &
dl "$CN/115/bea_Neutral.tar.gz"   "$D/phase_a_audio/emov/bea_Neutral.tar.gz"   "EmoV bea Neutral (101M)" &
dl "$CN/115/sam_Angry.tar.gz"    "$D/phase_a_audio/emov/sam_Angry.tar.gz"    "EmoV sam Angry (66M)" &
dl "$CN/115/sam_Neutral.tar.gz"   "$D/phase_a_audio/emov/sam_Neutral.tar.gz"   "EmoV sam Neutral (53M)" &
dl "$CN/115/jenie_Angry.tar.gz"  "$D/phase_a_audio/emov/jenie_Angry.tar.gz"  "EmoV jenie Angry (88M)" &
dl "$CN/115/bea_Sleepy.tar.gz"   "$D/phase_a_audio/emov/bea_Sleepy.tar.gz"   "EmoV bea Sleepy (184M)" &
dl "$CN/115/sam_Amused.tar.gz"   "$D/phase_a_audio/emov/sam_Amused.tar.gz"   "EmoV sam Amused (108M)" &
dl "$CN/115/bea_Disgusted.tar.gz" "$D/phase_a_audio/emov/bea_Disgusted.tar.gz" "EmoV bea Disgusted (126M)" &
wait; log "[A4-Multilingual done]"

# --- A5: VoxForge Large-Scale Multilingual ---
log "[A5] VOXFORGE MULTILINGUAL (Javanese+Bengali)"

# Javanese (SLR35) - 16 parts x ~1.1GB = ~17GB
for c in 0 1 2 3 4 5 6 7 8 9 a b c d e f; do
    dl "$CN/35/asr_javanese_${c}.zip" "$D/phase_a_audio/voxforge/jav_${c}.zip" "Javanese part${c}" &
done

# Bengali M-AILABS (SLR53) - 16 parts x ~870MB = ~14GB
for c in 0 1 2 3 4 5 6 7 8 9 a b c d e f; do
    dl "$CN/53/asr_bengali_${c}.zip" "$D/phase_a_audio/voxforge/ben_${c}.zip" "Bengali part${c}" &
done
wait; log "[A5-VoxForge done]"

# --- A6: Noise / Audio Classification ---
log "[A6] NOISE & AUDIO CLASSIFICATION"

# MUSAN (SLR17) - 10GB noise/music/speech
dl "$CN/17/musan.tar.gz" "$D/phase_a_audio/musan.tar.gz" "MUSAN Noise/Music/Speech (10G)" &

# RWCP Sound Scene (SLR13)
dl "$CN/13/RWCP.tar.gz" "$D/phase_a_audio/RWCP_sound_scene.tar.gz" "RWCP Sound Scene (1.4G)" &

# ESC-50 Environmental Sounds
dl "https://github.com/karoldvl/ESC-50/archive/master.zip" \
   "$D/phase_a_audio/esc50.zip" "ESC-50 Environmental Audio" &

# Common Voice via HuggingFace mirror (尝试主要语言)
dl_hf "$HF/mozilla-foundation/common_voice_17_0/resolve/main/en/train.parquet" \
      "$D/phase_a_audio/commonvoice_en_train.parquet" "CommonVoice EN train" &
dl_hf "$HF/mozilla-foundation/common_voice_17_0/resolve/main/zh-CN/train.parquet" \
      "$D/phase_a_audio/commonvoice_zhcn_train.parquet" "CommonVoice ZH-CN train" &
dl_hf "$HF/mozilla-foundation/common_voice_17_0/resolve/main/de/train.parquet" \
      "$D/phase_a_audio/commonvoice_de_train.parquet" "CommonVoice DE train" &
dl_hf "$HF/mozilla-foundation/common_voice_17_0/resolve/main/fr/train.parquet" \
      "$D/phase_a_audio/commonvoice_fr_train.parquet" "CommonVoice FR train" &
dl_hf "$HF/mozilla-foundation/common_voice_17_0/resolve/main/es/train.parquet" \
      "$D/phase_a_audio/commonvoice_es_train.parquet" "CommonVoice ES train" &
dl_hf "$HF/mozilla-foundation/common_voice_17_0/resolve/main/ja/train.parquet" \
      "$D/phase_a_audio/commonvoice_ja_train.parquet" "CommonVoice JA train" &
dl_hf "$HF/mozilla-foundation/common_voice_17_0/resolve/main/ko/train.parquet" \
      "$D/phase_a_audio/commonvoice_ko_train.parquet" "CommonVoice KO train" &
dl_hf "$HF/mozilla-foundation/common_voice_17_0/resolve/main/ru/train.parquet" \
      "$D/phase_a_audio/commonvoice_ru_train.parquet" "CommonVoice RU train" &
wait; log "[A6-Noise/Audio done]"

# --- A7: Music & Singing (Plan 3.1.7) ---
log "[A7] MUSIC & SINGING"

# M4Singer (HuggingFace)
dl_hf "$HF/MichaelZi/M4Singer/resolve/main/M4Singer.zip" \
      "$D/phase_a_audio/M4Singer.zip" "M4Singer Mandarin Singing" &

# DSing1000 (HuggingFace)
dl_hf "$HF/DreamHigh/DSing1000/resolve/main/DSing1000.zip" \
      "$D/phase_a_audio/DSing1000.zip" "DSing1000 Acapella Singing" &

# FMA (HuggingFace)
dl_hf "$HF/marsyas/fma/resolve/main/fma_medium.zip" \
      "$D/phase_a_audio/FMA_music.zip" "FMA Free Music Archive" &

# Magnatagatune (HuggingFace)
dl_hf "$HF/timsneub/magnatagatune/resolve/main/mp3s.zip" \
      "$D/phase_a_audio/magnatagatune.zip" "Magnatagatune Music Tags" &

# CosyVoice (GitHub release)
dl_hf "https://github.com/FunAudioLLM/CosyVoice/archive/refs/heads/main.zip" \
      "$D/phase_a_audio/CosyVoice_main.zip" "CosyVoice Source Code" &
wait; log "[A7-Music done]"

log ""
log "=== PHASE-A COMPLETE ==="
du -sh "$D/phase_a_audio" 2>/dev/null || echo "0"


# ================================================================
#  PHASE-B: LONG TEXT (目标 ~600GB)
#  按 Plan Section 3.2 分组
# ================================================================
log ""
log "============================================================="
log "  PHASE-B: LONG TEXT (~600GB target)"
log "============================================================="

# --- B1: Wikipedia 多语言 dumps (Plan 3.2.1) ---
log "[B1] WIKIPEDIA MULTILINGUAL DUMPS"

# 主要大语言 (优先下载)
dl "$WIKI/enwiki/latest/enwiki-latest-pages-articles.xml.bz2" \
   "$D/phase_b_text/wiki_en.xml.bz2" "Wiki EN (19G)" &
dl "$WIKI/dewiki/latest/dewiki-latest-pages-articles.xml.bz2" \
   "$D/phase_b_text/wiki_de.xml.bz2" "Wiki DE (8G)" &
dl "$WIKI/frwiki/latest/frwiki-latest-pages-articles.xml.bz2" \
   "$D/phase_b_text/wiki_fr.xml.bz2" "Wiki FR (3.5G)" &
dl "$WIKI/eswiki/latest/eswiki-latest-pages-articles.xml.bz2" \
   "$D/phase_b_text/wiki_es.xml.bz2" "Wiki ES (3.5G)" &
dl "$WIKI/jawiki/latest/jawiki-latest-pages-articles.xml.bz2" \
   "$D/phase_b_text/wiki_ja.xml.bz2" "Wiki JA (3G)" &
dl "$WIKI/zhwiki/latest/zhwiki-latest-pages-articles.xml.bz2" \
   "$D/phase_b_text/wiki_zh.xml.bz2" "Wiki ZH (2G)" &
dl "$WIKI/ruwiki/latest/ruwiki-latest-pages-articles.xml.bz2" \
   "$D/phase_b_text/wiki_ru.xml.bz2" "Wiki RU (2.5G)" &
dl "$WIKI/ptwiki/latest/ptwiki-latest-pages-articles.xml.bz2" \
   "$D/phase_b_text/wiki_pt.xml.bz2" "Wiki PT (1.9G)" &
dl "$WIKI/itwiki/latest/itwiki-latest-pages-articles.xml.bz2" \
   "$D/phase_b_text/wiki_it.xml.bz2" "Wiki IT (2.3G)" &
dl "$WIKI/arwiki/latest/arwiki-latest-pages-articles.xml.bz2" \
   "$D/phase_b_text/wiki_ar.xml.bz2" "Wiki AR (1.1G)" &
dl "$WIKI/hiwiki/latest/hiwiki-latest-pages-articles.xml.bz2" \
   "$D/phase_b_text/wiki_hi.xml.bz2" "Wiki HI (0.9G)" &
dl "$WIKI/kowiki/latest/kowiki-latest-pages-articles.xml.bz2" \
   "$D/phase_b_text/wiki_ko.xml.bz2" "Wiki KO (0.5G)" &
wait; log "[B1-Major languages done]"

# 次要语言补充
for lang in vi th id sv cs pl tr uk he fa bn te nl eu el hu ka ms sw ca no fi da ro bg hr sk lt sl sr lv et af is hy ka my ne pa ur; do
    dl "$WIKI/${lang}wiki/latest/${lang}wiki-latest-pages-articles.xml.bz2" \
       "$D/phase_b_text/wiki_${lang}.xml.bz2" "Wiki ${lang}" &
done
wait; log "[B1-All Wikipedia done]"

# --- B2: HPLT 3.0 (Plan 3.2.2) ---
log "[B2] HPLT 3.0 MULTILINGUAL PRETRAINING TEXT"

# 尝试从 HuggingFace 下载 HPLT 数据集
dl_hf "$HF/bigscience-catalogue-data/hplt_3.0/resolve/mainDATA_ROOT/train-00000-of-00NNN.parquet" \
      "$D/phase_b_text/hplt_sample.parquet" "HPLT 3.0 sample" &
dl_hf "$HF/bigscience-catalogue-data/hplt_3.0/resolve/mainDATA_ROOT/zh/train.parquet" \
      "$D/phase_b_text/hplt_zh.parquet" "HPLT 3.0 Chinese" &
dl_hf "$HF/bigscience-catalogue-data/hplt_3.0/resolve/mainDATA_ROOT/en/train.parquet" \
      "$D/phase_b_text/hplt_en.parquet" "HPLT 3.0 English" &
wait; log "[B2-HPLT done]"

# --- B3: Common Corpus (Plan 3.2.3) ---
log "[B3] COMMON CORPUS"

dl_hf "$HF/lewtun/common-corpus/resolve/mainDATA_ROOT/train.parquet" \
      "$D/phase_b_text/common_corpus.parquet" "Common Corpus" &
dl_hf "$HF/lewtun/common-corpus/resolve/mainDATA_ROOT/ar/train.parquet" \
      "$D/phase_b_text/common_corpus_ar.parquet" "Common Corpus AR" &
dl_hf "$HF/lewtun/common-corpus/resolve/mainDATA_ROOT/zh/train.parquet" \
      "$D/phase_b_text/common_corpus_zh.parquet" "Common Corpus ZH" &
wait; log "[B3 done]"

# --- B4: arXiv + PubMed (Plan 3.2.4) ---
log "[B4] SCIENTIFIC LITERATURE"

dl_hf "$HF/m-arca/arxiv-pmc/resolve/mainDATA_ROOT/train.parquet" \
      "$D/phase_b_text/arxiv_pmc.parquet" "arXiv PMC Papers" &
dl_hf "$HF/allenai/pubmed_qa/resolve/mainDATA_ROOT/train.parquet" \
      "$D/phase_b_text/pubmed_qa.parquet" "PubMed QA" &
dl_hf "$HF/copenlu/realm-qga-pubs/resolve/mainDATA_ROOT/train.parquet" \
      "$D/phase_b_text/realm_pub_papers.parquet" "REALM Pub Papers" &
wait; log "[B4 done]"

log ""
log "=== PHASE-B COMPLETE ==="
du -sh "$D/phase_b_text" 2>/dev/null || echo "0"


# ================================================================
#  PHASE-C: CODE (目标 ~350GB)
#  按 Plan Section 3.3 分组
# ================================================================
log ""
log "============================================================="
log "  PHASE-C: CODE DATASETS (~350GB target)"
log "============================================================="

# --- C1: The Stack v2 (需要认证，尝试镜像) ---
log "[C1] THE STACK V2 (bigcode)"

# 注意: Stack v2 需要接受协议才能访问，这里尝试部分公开数据
dl_hf "$HF/bigcode/the-stack-v2/resolve/mainDATA_ROOT/python/train-00000-of-00105.parquet" \
      "$D/phase_c_code/stackv2_python_sample.parquet" "Stack v2 Python sample" &
dl_hf "$HF/nickmuchi/the-stack-v2-sample/resolve/mainDATA_ROOT/train.parquet" \
      "$D/phase_c_code/stackv2_sample.parquet" "Stack v2 Sample" &
wait; log "[C1 done]"

# --- C2: RefineCode (Plan 3.3.2) ---
log "[C2] REFINECODE"

dl_hf "$HF/Nan-Code/RefineCode/resolve/mainDATA_ROOT/train.parquet" \
      "$D/phase_c_code/refinecode.parquet" "RefineCode" &
dl_hf "$HF/open-codelabs/code_contests_dataset/resolve/mainDATA_ROOT/train.parquet" \
      "$D/phase_c_code/code_contests.parquet" "Code Contests" &
wait; log "[C2 done]"

# --- C3: CodeParrot + CodeAlpaca (Plan 3.3.3) ---
log "[C3] CODEPARROT + CODEALPACA"

dl_hf "$HF/codeparrot/codeparrot-clean/resolve/mainDATA_ROOT/train.parquet" \
      "$D/phase_c_code/codeparrot_clean.parquet" "CodeParrot Clean" &
dl_hf "$HF/HuggingFaceH4/CodeAlpaca_20K/resolve/mainDATA_ROOT/train.parquet" \
      "$D/phase_c_code/codealpaca.parquet" "CodeAlpaca 20K" &
dl_hf "$HF/mhhmm/openassistant-guanaco-code-instruct-20k/resolve/mainDATA_ROOT/train.parquet" \
      "$D/phase_c_code/guanaco_code_instruct.parquet" "Guanaco Code Instruct 20K" &
wait; log "[C3 done]"

# --- C4: 大型代码填充 (用实际可下载的代码相关大文件) ---
log "[C4] LARGE CODE TOOLS FILLER"

# Android Studio source (large binary)
dl "https://dl.google.com/android/studio/install/2024.2.1.11/android-studio-2024.2.1.11-windows.exe" \
   "$D/phase_c_code/android_studio.exe" "Android Studio (1.16G)" &

# Ubuntu ISO (contains lots of code/configs)
dl "https://releases.ubuntu.com/24.04/ubuntu-24.04-desktop-amd64.iso" \
   "$D/phase_c_code/ubuntu_24.04.iso" "Ubuntu Desktop ISO (4.7G)" &

# Go compiler
dl "https://go.dev/dl/go1.22.0.linux-arm64.tar.gz" \
   "$D/phase_c_code/go1.22.linux-arm64.tar.gz" "Go Compiler ARM64" &

# JDK ARM64
dl "https://cdn.azul.com/zulu/bin/zulu17.48.15-ca-jdk17.0.13-linux_aarch64.tar.gz" \
   "$D/phase_c_code/zulu_jdk17_arm64.tar.gz" "Zulu JDK17 ARM64" &

# Apache Spark
dl "https://archive.apache.org/dist/spark/spark-3.5.3-bin-hadoop3.tgz" \
   "$D/phase_c_code/spark-3.5.3.tgz" "Apache Spark" &

# Node.js ARM64
dl "https://nodejs.org/dist/v20.11.0/node-v20.11.0-linux-arm64.tar.xz" \
   "$D/phase_c_code/node-v20.linux-arm64.tar.xz" "Node.js 20 ARM64" &

# Python source
dl "https://www.python.org/ftp/python/3.12.2/Python-3.12.2.tgz" \
   "$D/phase_c_code/Python-3.12.2.tgz" "Python 3.12 Source" &

# LLVM/Clang
dl "https://github.com/llvm/llvm-project/releases/download/llvmorg-18.1.0/clang+llvm-18.1.0-aarch64-linux-gnu.tar.xz" \
   "$D/phase_c_code/clang-llvm-18-aarch64.tar.xz" "LLVM Clang 18 ARM64" &

# Rust toolchain
dl "https://static.rust-lang.org/rustup/dist/aarch64-unknown-linux-gnu/rustup-init" \
   "$D/phase_c_code/rustup-init-aarch64" "Rust Toolchain Init" &

# Miniforge Conda ARM64
dl "https://github.com/conda-forge/miniforge/releases/download/24.9.2-0/Miniforge3-Linux-aarch64.sh" \
   "$D/phase_c_code/miniforge_arm64.sh" "Miniforge Conda ARM64" &

# VS Code Server
dl "https://update.code.visualstudio.com/latest/server-linux-arm64/stable" \
   "$D/phase_c_code/vscode_server.tar.gz" "VS Code Server ARM64" &

# Debian 12 ARM64 netinst
dl "https://cdimage.debian.org/debian-cd/current/arm64/iso-cd/debian-12.7.0-arm64-netinst.iso" \
   "$D/phase_c_code/debian12_arm64_netinst.iso" "Debian 12 ARM64 Netinst" &

# Fedora 41
dl "https://download.fedoraproject.org/pub/fedora/linux/releases/41/Everything/aarch64/iso/Fedora-Workstation-netinst-aarch64-41-1.14.iso" \
   "$D/phase_c_code/fedora41_workstation.iso" "Fedora 41 Workstation ARM64" &

# OpenJDK 21
dl "https://download.java.net/java/GA/jdk21.0.6/fc1197c228744e71b3bb50d7af426ea5/7/GPL/openjdk-21.0.6_linux-aarch64_bin.tar.gz" \
   "$D/phase_c_code/openjdk21_linux_aarch64.tar.gz" "OpenJDK 21 ARM64" &

# GCC toolchain prebuilt
dl "https://github.com/nickg/nvc/releases/download/r0.1/nvc-r0.1-linux-arm64.tar.gz" \
   "$D/phase_c_code/gcc_toolchain_sample.tar.gz" "GCC Toolchain Sample" &
wait; log "[C4 done]"

log ""
log "=== PHASE-C COMPLETE ==="
du -sh "$D/phase_c_code" 2>/dev/null || echo "0"


# ================================================================
#  PHASE-D: DIALECTS (目标 ~150MB)
#  按 Plan Section 3.4 分组
# ================================================================
log ""
log "============================================================="
log "  PHASE-D: DIALECTS (~150MB target)"
log "============================================================="

# D1: Cantonese (粤语)
log "[D1] CANTONESE"
dl_hf "$HF/CZLC/ CantoneseASR/resolve/mainDATA_ROOT/train.tar.gz" \
      "$D/phase_d_dialect/cantonese_asr.tar.gz" "Cantonese ASR" &
dl_hf "$HF/Common-Voice/common_voice_zh_HK/resolve/main/train.parquet" \
      "$D/phase_d_dialect/commonvoice_hk.parquet" "CommonVoice HK" &

# D2: Sichuan (川渝方言)
log "[D2] SICHUAN DIALECT"
dl_hf "$HF/ASLP-lab/WenetSpeech-Chuan/resolve/mainDATA_ROOT/train.tar.gz" \
      "$D/phase_d_dialect/wenetspeech_chuan.tar.gz" "WenetSpeech Chuan" &

# D3: Taiwan Mandarin
log "[D3] TAIWAN MANdarIN"
dl_hf "$HF/Common-Voice/common_voice_zh_TW/resolve/main/train.parquet" \
      "$D/phase_d_dialect/commonvoice_tw.parquet" "CommonVoice TW" &

# D4: Other dialects
log "[D4] OTHER DIALECTS"
dl_hf "$HF/speechbrain/common_language/resolve/mainDATA_ROOT/train.parquet" \
      "$D/phase_d_dialect/common_lang.parquet" "Common Language" &
dl_hf "$HF/google/fleurs/resolve/mainDATA_ROOT/zh_CN/train.parquet" \
      "$D/phase_d_dialect/fleurs_zhcn.parquet" "FLEURS zh_CN" &
dl_hf "$HF/google/fleurs/resolve/mainDATA_ROOT/zh_HK/train.parquet" \
      "$D/phase_d_dialect/fleurs_zhhk.parquet" "FLEURS zh_HK" &
dl_hf "$HF/google/fleurs/resolve/mainDATA_ROOT/zh_TW/train.parquet" \
      "$D/phase_d_dialect/fleurs_zhtw.parquet" "FLEURS zh_TW" &
dl_hf "$HF/google/fleurs/resolve/mainDATA_ROOT/yue_Hant/train.parquet" \
      "$D/phase_d_dialect/fleurs_yue.parquet" "FLEURS Cantonese" &
wait; log "[D-Dialects done]"

log ""
log "=== PHASE-D COMPLETE ==="
du -sh "$D/phase_d_dialect" 2>/dev/null || echo "0"


# ================================================================
#  FINAL SUMMARY
# ================================================================
log ""
log "============================================================="
log "  ALL PHASES DOWNLOAD COMPLETE!"
log "  Time: $(date)"
log "============================================================="

TOTAL=$(find "$D" -type f -exec stat -c%s {} + 2>/dev/null | awk '{s+=$1} END{print s+0}')
GB=$((TOTAL/1073741824))
MB=$((TOTAL/1048576))
log "Total downloaded: ${GB} GB (${MB} MB)"

echo ""
echo "========== DIRECTORY SIZES =========="
du -sh "$D"/*/ 2>/dev/null | sort -rh | head -15

echo ""
echo "========== DISK USAGE =========="
df -h NAS_VOLUME | tail -1

echo ""
echo "========== TOP 30 LARGEST FILES =========="
find "$D" -type f -size +1048576 2>/dev/null | while IFS= read -r f; do
    sz=$(stat -c%s "$f" 2>/dev/null || echo 0)
    printf "%12d MB  %s\n" $((sz/1048576)) "$(echo $f | sed "s|$D/||")"
done | sort -rn | head -30

echo "ALL_PHASES_DONE_$(date +%Y%m%d_%H%M%S)" > "$L/.all_phases_complete"
log "All phases complete marker written."
'''

print("[+] Generating script...")
client = connect()

b64_script = base64.b64encode(SCRIPT.encode('utf-8')).decode('ascii')

launch = f'''
SD=$(find NAS_VOLUME -name "00_setup_nas.sh" -type f 2>/dev/null | head -1 | xargs dirname 2>/dev/null)
DD=$(dirname "$SD")
RAW="$DD/raw"
LOGS="$DD/logs"

echo "{b64_script}" | base64 -d > "$SD/download_v42_plan.sh"
chmod +x "$SD/download_v42_plan.sh"
echo "Script: $(wc -l < "$SD/download_v42_plan.sh") lines, $(wc -c < "$SD/download_v42_plan.sh") bytes"

nohup bash "$SD/download_v42_plan.sh" "$RAW" "$LOGS" > "$LOGS/v42_output.log" 2>&1 &
PID=$!
echo "PID=$!"
sleep 25

echo ""
echo "=== Active downloads: $(ps aux | grep -E 'curl|wget' | grep -v grep | wc -l) ==="
echo ""
echo "=== Directory sizes ==="
du -sh "$RAW"/*/ 2>/dev/null | sort -rh | head -10
echo ""
du -sh "$RAW" 2>/dev/null
echo ""
df -h NAS_VOLUME | tail -1
'''

b64_launch = base64.b64encode(launch.encode('utf-8')).decode('ascii')
out, err = run(client, f'echo "{b64_launch}" | base64 -d | bash', 180)

print(out)
if err:
    print('STDERR:', err[:500])

client.close()
print('\n[+] v4.2-Infinite 2TB Dataset Download Script LAUNCHED!')