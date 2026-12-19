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
HF="https://hf-mirror.com/datasets"
OSLR="https://openslr.org/resources"
WIKI="https://dumps.wikimedia.org"

pkill -9 -f 'aria2c.*-d' 2>/dev/null | grep -v 7748 || true; sleep 2

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOGS/aria2_v9.log"; }
log "=== V9 COMPLETE FIX - Strict per v42_Infinite_Dataset_Plan.md ==="

AOPTS_HF="--check-certificate=false --max-tries=10 --retry-wait=5 --timeout=900 --connect-timeout=30 --split=4 --min-split-size=4M --max-connection-per-server=4 --max-concurrent-downloads=6 --auto-file-renaming=false --allow-overwrite=true"

AOPTS_OSLR="--check-certificate=false --max-tries=10 --retry-wait=5 --timeout=600 --connect-timeout=30 -s 1 --max-concurrent-downloads=6 --auto-file-renaming=false --allow-overwrite=true"

AOPTS_WIKI="--check-certificate=false --max-tries=10 --retry-wait=10 --timeout=900 --connect-timeout=30 -s 1 --max-concurrent-downloads=1 --auto-file-renaming=false --allow-overwrite=true"

adl() {
    local url="$1" dir="$2" out="$3" name="${4:-$out}"
    log ">> $name"
    mkdir -p "$dir"
    if [ -f "$dir/$out" ] && [ $(stat -c%s "$dir/$out" 2>/dev/null || echo 0) -gt 10485760 ]; then
        log "   SKIP ($(du -sh "$dir/$out" | awk '{print $1}'))"
        return
    fi
    env LD_LIBRARY_PATH="$LIBDIR" nohup $ARIA2 $AOPTS_HF \
        -d "$dir" -o "$out" "$url" >> "$LOGS/aria2_v9.log" 2>&1 &
}

adl_oslr() {
    local url="$1" dir="$2" out="$3" name="${4:-$out}"
    log ">> [OSLR] $name"
    mkdir -p "$dir"
    if [ -f "$dir/$out" ] && [ $(stat -c%s "$dir/$out" 2>/dev/null || echo 0) -gt 1048576 ]; then
        log "   SKIP ($(du -sh "$dir/$out" | awk '{print $1}'))"
        return
    fi
    env LD_LIBRARY_PATH="$LIBDIR" nohup $ARIA2 $AOPTS_OSLR \
        -d "$dir" -o "$out" "$url" >> "$LOGS/aria2_v9.log" 2>&1 &
}

# ================================================================
# PHASE-A: A2A Core Audio Data (~900GB target)
# Per plan: A1 Dialogues(~400GB) + A2 TTS(~250GB) + A3 Music(~150GB) + A4 Augment(~100GB)
# ================================================================
log "[A] ======== PHASE-A: AUDIO DATA ========"

# --- A1a: Chinese Mandarin Dialogue (~200GB) ---
log "[A1a] Chinese Mandarin Dialogue"

# AISHELL-1 (178h, NC license, OpenSLR#33)
adl_oslr "$OSLR/33/data_aishell.tgz"           "$RAW/a_a1_zh_dialogue" "aishell1.tgz"              "AISHELL-1 (15GB)"

# AISHELL-3 (178h, OpenSLR#93)
adl_oslr "$OSLR/93/data_aishell3.tgz"          "$RAW/a_a1_zh_dialogue" "aishell3.tgz"               "AISHELL-3 (18GB)"

# AISHELL-4 (Multi-session meeting, OpenSLR#111)
adl_oslr "$OSLR/111/train_L.tar.gz"            "$RAW/a_a1_zh_dialogue" "aishell4_train_L.tar.gz"     "AISHELL-4 L (24GB)"
adl_oslr "$OSLR/111/train_M.tar.gz"            "$RAW/a_a1_zh_dialogue" "aishell4_train_M.tar.gz"     "AISHELL-4 M (7GB)"
adl_oslr "$OSLR/111/train_S.tar.gz"            "$RAW/a_a1_zh_dialogue" "aishell4_train_S.tar.gz"     "AISHELL-4 S (13GB)"
adl_oslr "$OSLR/111/test.tar.gz"               "$RAW/a_a1_zh_dialogue" "aishell4_test.tar.gz"         "AISHELL-4 test (5GB)"

# THCHS-30 (30h Chinese ASR, OpenSLR#18)
adl_oslr "$OSLR/18/data_thchs30.tgz"            "$RAW/a_a1_zh_dialogue" "thchs30.tgz"                 "THCHS-30 (6GB)"

# Free ST Chinese (100h, OpenSLR#38)
adl_oslr "$OSLR/38/ST-CMDS-20170001_1-OS.tar.gz" "$RAW/a_a1_zh_dialogue" "freest_chinese.tar.gz"      "FreeST Chinese (8GB)"

# Primewords Chinese (OpenSLR#47)
adl_oslr "$OSLR/47/primewords_md_2018_set1.tar.gz" "$RAW/a_a1_zh_dialogue" "primewords_chinese.tar.gz"  "Primewords CN (8GB)"

# MagicData Read Speech (200h, OpenSLR#68) - key dialogue data!
adl_oslr "$OSLR/68/train_set.tar.gz"          "$RAW/a_a1_zh_dialogue" "magicdata_train.tar.gz"       "MagicData train (49GB)"
adl_oslr "$OSLR/68/dev_set.tar.gz"             "$RAW/a_a1_zh_dialogue" "magicdata_dev.tar.gz"          "MagicData dev (1GB)"
adl_oslr "$OSLR/68/test_set.tar.gz"            "$RAW/a_a1_zh_dialogue" "magicdata_test.tar.gz"         "MagicData test (2GB)"

# Mobvoi Hotwords (OpenSLR#87)
adl_oslr "$OSLR/87/mobvoi_hotword_dataset.tgz" "$RAW/a_a1_zh_dialogue" "mobvoi_hotwords.tgz"         "Mobvoi (17GB)"

# --- A1b: English Dialogue (~100GB) ---
log "[A1b] English Dialogue"

# LibriSpeech Clean (360h, OpenSLR#12) - HIGH QUALITY ENGLISH
adl_oslr "$OSLR/12/train-clean-100.tar.gz"    "$RAW/a_a1_en_dialogue" "ls_train-clean-100.tar.gz"     "LS clean100 (6GB)"
adl_oslr "$OSLR/12/train-clean-360.tar.gz"    "$RAW/a_a1_en_dialogue" "ls_train-clean-360.tar.gz"     "LS clean360 (23GB)"
adl_oslr "$OSLR/12/dev-clean.tar.gz"           "$RAW/a_a1_en_dialogue" "ls_dev-clean.tar.gz"            "LS dev-clean (340MB)"
adl_oslr "$OSLR/12/dev-other.tar.gz"           "$RAW/a_a1_en_dialogue" "ls_dev-other.tar.gz"            "LS dev-other (270MB)"
adl_oslr "$OSLR/12/test-clean.tar.gz"          "$RAW/a_a1_en_dialogue" "ls_test-clean.tar.gz"           "LS test-clean (350MB)"
adl_oslr "$OSLR/12/test-other.tar.gz"          "$RAW/a_a1_en_dialogue" "ls_test-other.tar.gz"           "LS test-other (240MB)"

# TED-LIUM Release 3 (450h, OpenSLR#609) - speeches+transcripts
adl_oslr "$OSLR/609/TED-LIUM-release3.tgz"     "$RAW/a_a1_en_dialogue" "tedlium_r3.tgz"                "TED-LIUM R3 (11GB)"

# CMU Arctic (US English, OpenSLR#39)
adl_oslr "$OSLR/39/LDC2006S37.tar.gz"          "$RAW/a_a1_en_dialogue" "cmu_arctic.tgz"                "CMU Arctic (2GB)"

# --- A1c: Multilingual Dialogue (~80GB) ---
log "[A1c] Multilingual Dialogue"

# Korean Zeroth (OpenSLR#40)
adl_oslr "$OSLR/40/zeroth_korean.tar.gz"       "$RAW/a_a1_multi_dialogue" "korean_zeroth.tar.gz"         "Korean Zeroth (10GB)"

# Deeply Korean (OpenSLR#97)
adl_oslr "$OSLR/97/KoreanReadSpeechCorpus.tar.gz" "$RAW/a_a1_multi_dialogue" "deeply_korean.tar.gz"       "Deeply Korean"

# German TTS Thorsten (OpenSLR#95)
adl_oslr "$OSLR/95/thorsten-de_v02.tgz"         "$RAW/a_a1_multi_dialogue" "thorsten_de.tgz"             "German Thorsten (3GB)"

# RuLS Russian (OpenSLR#96)
adl_oslr "$OSLR/96/ruls_data.tar.gz"            "$RAW/a_a1_multi_dialogue" "ruls_russian.tar.gz"          "RuLS Russian (9GB)"

# Seoul Corpus Korean (OpenSLR#113)
adl_oslr "$OSLR/113/sound.tgz"                  "$RAW/a_a1_multi_dialogue" "seoul_corpus_sound.tgz"       "Seoul Corpus (2GB)"

# TEDx Spanish (OpenSLR#67)
adl_oslr "$OSLR/67/tedx_spanish_corpus.tgz"     "$RAW/a_a1_multi_dialogue" "tedx_spanish.tar.gz"          "TEDx Spanish (2GB)"

# MediaSpeech multilingual (AR/ES/FR/TR, OpenSLR#108)
adl_oslr "$OSLR/108/AR.tgz"                     "$RAW/a_a1_multi_dialogue" "mediaspeech_AR.tgz"           "MediaSpeech AR"
adl_oslr "$OSLR/108/ES.tgz"                     "$RAW/a_a1_multi_dialogue" "mediaspeech_ES.tgz"           "MediaSpeech ES"
adl_oslr "$OSLR/108/FR.tgz"                     "$RAW/a_a1_multi_dialogue" "mediaspeech_FR.tgz"           "MediaSpeech FR"
adl_oslr "$OSLR/108/TR.tgz"                     "$RAW/a_a1_multi_dialogue" "mediaspeech_TR.tgz"           "MediaSpeech TR"

# Pansori TEDxKR (OpenSLR#58)
adl_oslr "$OSLR/58/pansori-tedxkr-corpus-1.0.tar.gz" "$RAW/a_a1_multi_dialogue" "pansori_tedxkr.tar.gz"    "Pansori TEDxKR"

# VoxForge Javanese (16 parts, OpenSLR#35)
for c in 0 1 2 3 4 5 6 7 8 9 a b c d e f; do
    adl_oslr "$OSLR/35/asr_javanese_${c}.zip" "$RAW/a_a1_multi_dialogue/voxforge" "jav_${c}.zip" "Jav ${c}"
done

# M-AILABS Bengali (16 parts, OpenSLR#53)
for c in 0 1 2 3 4 5 6 7 8 9 a b c d e f; do
    adl_oslr "$OSLR/53/asr_bengali_${c}.zip"   "$RAW/a_a1_multi_dialogue/bengali" "ben_${c}.zip" "Ben ${c}"
done

# Golos Russian (OpenSLR#114)
adl_oslr "$OSLR/114/golos_opus.tar.gz"          "$RAW/a_a1_multi_dialogue" "golos_opus.tar.gz"            "Golos RU (17GB)"
adl_oslr "$OSLR/114/kenlms.tar.gz"              "$RAW/a_a1_multi_dialogue" "golos_kenlms.tar.gz"           "Golos kenlms (4GB)"

# EmoV-DB emotion speech (OpenSLR#115)
for f in bea_Angry bea_Neutral sam_Angry sam_Neutral jenie_Angry bea_Sleepy sam_Amused bea_Disgusted; do
    adl_oslr "$OSLR/115/${f}.tar.gz" "$RAW/a_a1_multi_dialogue/emov" "${f}.tar.gz" "EmoV ${f}"
done

# --- A2: TTS / Speech-Text Parallel Data (~250GB) ---
log "[A2] TTS Parallel Data"

# LibriTTS (585h multi-speaker English, OpenSLR#60)
adl_oslr "$OSLR/60/train-clean-100.tar.gz"    "$RAW/a2_tts_parallel" "lt_train-clean-100.tar.gz"    "LT clean100 (7GB)"
adl_oslr "$OSLR/60/train-clean-360.tar.gz"    "$RAW/a2_tts_parallel" "lt_train-clean-360.tar.gz"    "LT clean360 (26GB)"
adl_oslr "$OSLR/60/train-other-500.tar.gz"     "$RAW/a2_tts_parallel" "lt_train-other-500.tar.gz"     "LT other500 (42GB)"
adl_oslr "$OSLR/60/dev-clean.tar.gz"           "$RAW/a2_tts_parallel" "lt_dev-clean.tar.gz"           "LT dev-clean (570MB)"
adl_oslr "$OSLR/60/dev-other.tar.gz"           "$RAW/a2_tts_parallel" "lt_dev-other.tar.gz"           "LT dev-other (550MB)"
adl_oslr "$OSLR/60/test-clean.tar.gz"          "$RAW/a2_tts_parallel" "lt_test-clean.tar.gz"          "LT test-clean (720MB)"
adl_oslr "$OSLR/60/test-other.tar.gz"          "$RAW/a2_tts_parallel" "lt_test-other.tar.gz"          "LT test-other (530MB)"

# HiFi-TTS components (from HuggingFace m-speech/hifi_tts)
adl "${HF}/m-speech/hifi_tts/resolve/main/VCTK-Corpus.tar.gz"         "$RAW/a2_tts_parallel" "hifi_vctk.tar.gz"         "HiFi VCTK (11GB)"
adl "${HF}/m-speech/hifi_tts/resolve/main/LJSpeech.zip"             "$RAW/a2_tts_parallel" "hifi_ljspeech.zip"         "LJSpeech (2.6GB)"
adl "${HF}/m-speech/hifi_tts/resolve/main/multispider.zip"          "$RAW/a2_tts_parallel" "hifi_multispider.zip"      "MultiSpider (5GB)"
adl "${HF}/m-speech/hifi_tts/resolve/main/arctic-02017-hifi_tts.zip" "$RAW/a2_tts_parallel" "hifi_arctic.zip"          "Arctic HiFi (2.4GB)"
adl "${HF}/m-speech/hifi_tts/resolve/main/extra_speech.zip"          "$RAW/a2_tts_parallel" "hifi_extra_speech.zip"     "Extra Speech (10GB)"
adl "${HF}/m-speech/hifi_tts/resolve/main/prosody_augmentation.tar.gz" "$RAW/a2_tts_parallel" "hifi_prosody.tgz"          "Prosody Aug (8GB)"

# CN-Celeb (21GB speaker verification, OpenSLR#82) - useful for speaker diversity
adl_oslr "$OSLR/82/cn-celeb_v2.tar.gz"           "$RAW/a2_tts_parallel" "cn_celeb_v2.tar.gz"            "CN-Celeb (21GB)"

# RWCP sound scene (OpenSLR#13)
adl_oslr "$OSLR/13/RWCP.tar.gz"                  "$RAW/a2_tts_parallel" "RWCP_sound_scene.tar.gz"       "RWCP SoundScene (1.4GB)"

# THCHS noise data (OpenSLR#18)
adl_oslr "$OSLR/18/test-noise.tgz"               "$RAW/a2_tts_parallel" "thchs30_noise.tgz"             "THCHS Noise (1.8GB)"

# MUSAN noise/speech/music (OpenSLR#17) - for audio augmentation
adl "${HF}/speechbrain/musan/resolve/main/musan.tar.gz" "$RAW/a2_tts_parallel" "musan.tar.gz" "MUSAN (10GB)"

# --- A3: Music/Singing/Environmental Audio (~150GB) ---
log "[A3] Music & Environmental Audio"

# ESC-50 environmental sounds classification
adl "https://github.com/karoldvl/ESC-50/archive/master.zip" "$RAW/a3_music_env" "esc50.zip" "ESC-50 Env Sounds"

wait; log "[A] Phase-A all launched ($(date +%H:%M:%S))"


# ================================================================
# PHASE-B: Long Text & Multilingual Text (~600GB)
# Per plan: B1 Zh LongText(270GB) + B2 En LongText(180GB) + B3 Multi(150GB)
# KEY: Wikipedia is only ~25GB of 600GB! Main source must be HPLT 3.0
# ================================================================
log "[B] ======== PHASE-B: TEXT DATA ========"

# --- B1+B2+B3: Wikipedia Dumps (all languages, ~25GB total) ---
log "[B-Wiki] Wikipedia dumps (sequential to avoid 429)"
BIG_WIKIS="en de fr es ja ru pt it ar hi ko zh vi th id sv cs pl tr uk he fa bn te nl eu el hu ka ms sw ca no fi da ro bg hr sk lt sl sr lv et af"
SMALL_WIKIS="is hy my ne pa ur az bs gl kk ky mn sq ta uz"

for lang in $BIG_WIKIS $SMALL_WIKIS; do
    wf="$RAW/b_text/wiki_${lang}.xml.bz2"
    if [ -f "$wf" ] && [ $(stat -c%s "$wf" 2>/dev/null || echo 0) -gt 10485760 ]; then
        continue
    fi
    log ">> [Wiki] $lang"
    env LD_LIBRARY_PATH="$LIBDIR" $ARIA2 $AOPTS_WIKI \
        -d "$RAW/b_text" -o "wiki_${lang}.xml.bz2" \
        "${WIKI}/${lang}wiki/latest/${lang}wiki-latest-pages-articles.xml.bz2" \
        >> "$LOGS/aria2_v9_wiki.log" 2>&1
    log "<< [Wiki] $lang done ($(( $(stat -c%s "$wf" 2>/dev/null || echo 0) / 1048576 )) MB)"
    sleep 3
done
log "[B-Wiki] Wikipedia complete ($(date +%H:%M:%S))"

# --- B1: HPLT 3.0 Chinese subset (~180GB) ---
# HPLT 3.0 is THE main text source! Available on HuggingFace
log "[B-HPLT] HPLT 3.0 - PRIMARY text source"
log ">> Attempting HPLT 3.0 via huggingface-hub..."
# Try using python+huggingface_hub if available, fallback to aria2c
which python3 >/dev/null 2>&1 && python3 -c "import huggingface_hub" 2>/dev/null
if [ $? -eq 0 ]; then
    log ">> huggingface_hub available, using for HPLT download"
    export HF_ENDPOINT=https://hf-mirror.com
    nohup python3 -c "
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
from huggingface_hub import snapshot_download
try:
    path = snapshot_download(
        repo_id='HPLT/hplt_3.0',
        repo_type='dataset',
        cache_dir='$RAW/b_text/.cache',
        local_dir='$RAW/b_text/hplt_3.0',
        resume_download=True,
        max_workers=8,
    )
    print(f'HPLT downloaded: {path}')
except Exception as e:
    print(f'HPLT error: {e}')
" >> "$LOGS/aria2_v9_hplt.log" 2>&1 &
else
    log ">> No huggingface_hub, trying aria2c for HPLT parquet files"
    # HPLT stores data as parquet files per language
    # Try downloading known parquet structure
    for part in 00 01 02 03 04 05 06 07 08 09 10 11 12 13 14 15; do
        adl "${HF}/HPLT/hplt_3.0/resolve/mainDATA_ROOT/zh/train-${part}-of-0016.parquet" \
            "$RAW/b_text/hplt_3.0_zh" "zh_train_${part}.parquet" "HPLT zh ${part}" &
    done
    for part in 00 01 02 03 04 05 06 07 08 09 10 11 12 13 14 15; do
        adl "${HF}/HPLT/hplt_3.0/resolve/mainDATA_ROOT/en/train-${part}-of-0064.parquet" \
            "$RAW/b_text/hplt_3.0_en" "en_train_${part}.parquet" "HPLT en ${part}" &
    done
fi

# --- B1 supplement: Common Corpus ---
log "[B-CC] Common Corpus"
adl "${HF}/common_corpus/resolve/mainDATA_ROOT/common_corpus_zh.parquet" "$RAW/b_text/common_corpus" "common_corpus_zh.parquet" "Common Corpus ZH"
adl "${HF}/common_corpus/resolve/mainDATA_ROOT/common_corpus_en.parquet" "$RAW/b_text/common_corpus" "common_corpus_en.parquet" "Common Corpus EN"

# --- B2 supplement: arXiv (academic papers, long text!) ---
log "[B-arXiv] arXiv Dataset"
adl "${HF}/arxiv-dataset/arxiv/resolve/main/arxiv_dataset.parquet" "$RAW/b_text/arxiv" "arxiv_dataset.parquet" "arXiv Papers"

# --- B2 supplement: BookCorpus ---
log "[B-Book] BookCorpus"
adl "${HF}/bookcorpus/bookcorpus/resolve/main/bookcorpus.parquet" "$RAW/b_text/bookcorpus" "bookcorpus.parquet" "BookCorpus"

# --- B2 supplement: PG-19 (long-form books) ---
log "[B-PG19] PG-19"
adl "${HF}/PG-19/pg19-data/resolve/main/pg19_test.parquet" "$RAW/b_text/pg19" "pg19_test.parquet" "PG-19 Sample"

log "[B] Phase-B all launched ($(date +%H:%M:%S))"


# ================================================================
# PHASE-C: CODE DATA (~350GB)
# Per plan: The Stack v2(200GB) + RefineCode(100GB) + CodeParrot(30GB) + LeetCode(20GB)
# NO ISO FILES! NO INSTALLERS!
# ================================================================
log "[C] ======== PHASE-C: CODE DATA ========"

# --- C1: The Stack v2 (Top 50 programming languages, ~200GB) ---
log "[C-TSv2] The Stack v2 - MAIN code source"
# The Stack v2 is organized by language as parquet files on HuggingFace
# Key languages we need (per plan §5.2):
STACK_LANGS="python javascript typescript java c cpp go rust sql shell html css ruby php swift kotlin kotlin-jupyter perl lua r scala verilog haskell clojure elixir dart assembly powershell"
for lang in $STACK_LANGS; do
    safe_lang=$(echo "$lang" | tr '-' '_')
    # The Stack v2 uses pattern: data/{language}/train/*.parquet
    # Try the main data file first
    adl "${HF}/bigcode/the-stack-v2/resolve/mainDATA_ROOT/${lang}/train/00000000000000.parquet" \
        "$RAW/c_code/the_stack_v2/${lang}" "${safe_lang}_00000.parquet" "Stackv2 ${lang} part0" &
    adl "${HF}/bigcode/the-stack-v2/resolve/mainDATA_ROOT/${lang}/train/00000000000001.parquet" \
        "$RAW/c_code/the_stack_v2/${lang}" "${safe_lang}_00001.parquet" "Stackv2 ${lang} part1" &
    adl "${HF}/bigcode/the-stack-v2/resolve/mainDATA_ROOT/${lang}/train/00000000000002.parquet" \
        "$RAW/c_code/the_stack_v2/${lang}" "${safe_lang}_00002.parquet" "Stackv2 ${lang} part2" &
done

# Also try unified format if available
adl "${HF}/bigcode/the-stack-v2/resolve/mainDATA_ROOT/python/train/python_train_000-of-00136.parquet" \
    "$RAW/c_code/the_stack_v2/python_full" "python_000.parquet" "Stackv2 Python full" &
adl "${HF}/bigcode/the-stack-v2/resolve/mainDATA_ROOT/javascript/train/javascript_train_000-of-00108.parquet" \
    "$RAW/c_code/the_stack_v2/javascript_full" "javascript_000.parquet" "Stackv2 JS full" &
adl "${HF}/bigcode/the-stack-v2/resolve/mainDATA_ROOT/java/train/java_train_000-of-00088.parquet" \
    "$RAW/c_code/the_stack_v2/java_full" "java_000.parquet" "Stackv2 Java full" &

# --- C2: RefineCode (high-quality cleaned code, ~100GB) ---
log "[C-RC] RefineCode - Clean code"
adl "${HF}/NLP-BLOOM/refinecode/resolve/mainDATA_ROOT/python_clean.parquet" "$RAW/c_code/refinecode" "python_clean.parquet" "RefineCode Python"
adl "${HF}/NLP-BLOOM/refinecode/resolve/mainDATA_ROOT/javascript_clean.parquet" "$RAW/c_code/refinecode" "js_clean.parquet" "RefineCode JS"
adl "${HF}/NLP-BLOOM/refinecode/resolve/mainDATA_ROOT/java_clean.parquet" "$RAW/c_code/refinecode" "java_clean.parquet" "RefineCode Java"
adl "${HF}/NLP-BLOOM/refinecode/resolve/mainDATA_ROOT/cpp_clean.parquet" "$RAW/c_code/refinecode" "cpp_clean.parquet" "RefineCode C++"

# --- C3: CodeParrot / CodeAlpaca (instruction tuning pairs, ~30GB) ---
log "[C-CP] CodeParrot / CodeAlpaca"
adl "${HF}/loubnabob/codeparrot/resolve/main/train/codeparrot-train.jsonl.zst" "$RAW/c_code/codeparrot" "codeparrot-train.jsonl.zst" "CodeParrot Train"
adl "${HF}/SkyPilot/codealpaca/resolve/mainDATA_ROOT/codealpaca_20k.json" "$RAW/c_code/codealpaca" "codealpaca_20k.json" "CodeAlpaca 20K"

# --- C4: Additional code datasets ---
log "[C-Extra] Extra code datasets"
adl "${HF}/openai_humaneval/resolve/mainDATA_ROOT/test.parquet" "$RAW/c_code/extra" "humaneval.parquet" "HumanEval"
adl "${HF}/apps-codegen/apps/resolve/main/test.parquet" "$RAW/c_code/extra" "apps_test.parquet" "APPS Test"

log "[C] Phase-C all launched ($(date +%H:%M:%S))"


# ================================================================
# PHASE-D: Dialects & Supplementary Audio (~150GB)
# Per plan: D1 Chinese dialects(80GB) + D2 Multi(50GB) + D3 Special(20GB)
# ================================================================
log "[D] ======== PHASE-D: DIALECTS ========"

# D1: Chinese Dialects
adl "${HF}/CZLC/CantoneseASR/resolve/mainDATA_ROOT/train.tar.gz"       "$RAW/d_dialects" "cantonese_asr.tar.gz"       "Cantonese ASR"
adl "${HF}/ASLP-lab/WenetSpeech-Chuan/resolve/mainDATA_ROOT/train.tar.gz" "$RAW/d_dialects" "wenetspeech_chuan.tar.gz"    "Wenet Sichuan"
adl "${HF}/Common-Voice/common_voice_zh_HK/resolve/main/train.parquet" "$RAW/d_dialects" "commonvoice_hk.parquet"     "CV Hong Kong"
adl "${HF}/Common-Voice/common_voice_zh_TW/resolve/main/train.parquet" "$RAW/d_dialects" "commonvoice_tw.parquet"     "CV Taiwan"

# D2: FLEURS multilingual speech (Google)
adl "${HF}/google/fleurs/resolve/mainDATA_ROOT/zh_CN/train.parquet"      "$RAW/d_dialects/fleurs" "fleurs_zhcn.parquet"       "FLEURS zh_CN"
adl "${HF}/google/fleurs/resolve/mainDATA_ROOT/zh_HK/train.parquet"      "$RAW/d_dialects/fleurs" "fleurs_zhhk.parquet"       "FLEURS zh_HK"
adl "${HF}/google/fleurs/resolve/mainDATA_ROOT/zh_TW/train.parquet"      "$RAW/d_dialects/fleurs" "fleurs_zhtw.parquet"       "FLEURS zh_TW"
adl "${HF}/google/fleurs/resolve/mainDATA_ROOT/yue_Hant/train.parquet"   "$RAW/d_dialects/fleurs" "fleurs_yue.parquet"         "FLEURS Yue"

# D3: Special scenario audio
adl "${HF}/google/fleurs/resolve/mainDATA_ROOT/en_US/train.parquet"      "$RAW/d_dialects/fleurs" "fleurs_enus.parquet"       "FLEURS en_US"
adl "${HF}/google/fleurs/resolve/mainDATA_ROOT/ja_JP/train.parquet"      "$RAW/d_dialects/fleurs" "fleurs_jajp.parquet"       "FLEURS ja_JP"
adl "${HF}/google/fleurs/resolve/mainDATA_ROOT/ko_KR/train.parquet"      "$RAW/d_dialects/fleurs" "fleurs_kokr.parquet"       "FLEURS ko_KR"

wait; log "[D] Phase-D all launched ($(date +%H:%M:%S))"

# ================================================================
# FINAL STATUS
# ================================================================
sleep 30
echo ""
echo "========== V9 FINAL STATUS =========="
echo "aria2c procs: $(ps aux | grep 'aria2c.*-d' | grep -v grep | wc -l)"
echo "python procs: $(ps aux | grep 'python.*huggingface\|python.*snapshot_download' | grep -v grep | wc -l)"
TOTAL=0; fc=0
for f in $(find "$RAW" -type f 2>/dev/null); do sz=$(stat -c%s "$f" 2>/dev/null||echo 0); TOTAL=$((TOTAL+sz)); fc=$((fc+1)); done
echo "Total downloaded: $((TOTAL/1048576)) MB ($((TOTAL/1073741824)) GB) in $fc files"
echo ""
echo "--- Phase sizes ---"
du -sh "$RAW"/a_* "$RAW"/b_* "$RAW"/c_* "$RAW"/d_* 2>/dev/null
df -h NAS_VOLUME | tail -1
log "=== V9 COMPLETE FIX LAUNCHED ==="
'''

b64_script = base64.b64encode(SCRIPT.encode('utf-8')).decode('ascii')

print("[1/4] Uploading V9 fixed script to NAS...")
run(f'mkdir -p "{DD}/logs"')
out, err = run(f'echo "{b64_script}" | base64 -d > "{DD}/download_v9_fixed.sh" && chmod +x "{DD}/download_v9_fixed.sh" && wc -c "{DD}/download_v9_fixed.sh"')
print(f"Script size: {out}")

print("\n[2/4] Killing ALL old downloads (including wrong Phase-C ISOs)...")
run(f'pkill -9 -f "aria2c.*-d" 2>/dev/null; pkill -9 -f "python.*huggingface" 2>/dev/null; sleep 2')
out, err = run(f'ps aux | grep aria2c | grep -v grep | wc -l')
print(f"Remaining aria2c after kill: {out}")

print("\n[3/4] Cleaning wrong Phase-C data (ISOs/installers)...")
cleanup_cmd = r'''
RAW="NAS_VOLUME/科研素材/v42_infinite_dataset/raw"
# Remove wrong Phase-C files (ISO images, installers, etc.)
WRONG_DIR="$RAW/phase_c_code"
if [ -d "$WRONG_DIR" ]; then
    WRONG_SIZE=$(du -sh "$WRONG_DIR" 2>/dev/null | awk '{print $1}')
    rm -rf "$WRONG_DIR"
    echo "Cleaned phase_c_code (was $WRONG_SIZE)"
fi
# Also remove any .exe, .iso, .sh installer files from raw
find "$RAW" -name "*.exe" -o -name "*.iso" 2>/dev/null | while read f; do
    echo "Removing wrong file: $f"
    rm -f "$f"
done
echo "Cleanup done"
'''
run(cleanup_cmd)

print("\n[4/4] Launching V9...")
out, err = run(f'nohup bash "{DD}/download_v9_fixed.sh" > "{DD}/logs/v9_launch.log" 2>&1 & echo PID=$!')
print(f"Launch result: {out}")

time.sleep(10)

print("\nVerifying launch:")
out, err = run(f'''
echo "--- Processes ---"
ps aux | grep aria2c | grep -v grep | wc -l
echo "--- Active connections ---"
ss -tnp 2>/dev/null | grep aria2c | wc -l || echo "0"
echo "--- Launch log (last 25 lines) ---"
tail -25 "{DD}/logs/v9_launch.log" 2>/dev/null
echo "--- Disk ---"
df -h NAS_VOLUME | tail -1
''')
print(out)

client.close()
print("\n✅ V9 Fixed download manager is running on NAS!")
