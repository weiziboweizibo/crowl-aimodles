import paramiko
import base64, time

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=120):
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
OSLR="https://openslr.org/resources"
WIKI="https://dumps.wikimedia.org"

pkill -9 -f 'aria2c.*-d' 2>/dev/null | grep -v 7748 || true
pkill -9 -f 'python.*huggingface' 2>/dev/null || true
sleep 3

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOGS/aria2_v10.log"; }
log "=== V10 FINAL FIX - OpenSLR(aria2c) + HF(huggingface-cli) + Wiki(aria2c) ==="

# ============================================================
# STEP 0: Ensure huggingface-cli is available on NAS
# ============================================================
log "[0] Checking/installing huggingface-cli..."
if ! command -v huggingface-cli >/dev/null 2>&1; then
    log ">> Installing huggingface_hub..."
    pip3 install -q huggingface_hub[cli] 2>&1 | tail -3 || pip install -q huggingface_hub[cli] 2>&1 | tail -3
    log ">> Done installing"
else
    log ">> huggingface-cli already available: $(which huggingface-cli)"
fi

# ============================================================
# ARIA2C CONFIGS
# ============================================================
# OpenSLR: single connection per file (no split), MANY parallel files
AOPTS_OSLR="--check-certificate=false --max-tries=15 --retry-wait=10 --timeout=900 --connect-timeout=30 -s 1 --max-concurrent-downloads=10 --auto-file-renaming=false --allow-overwrite=true"

# Wikipedia: single connection, sequential
AOPTS_WIKI="--check-certificate=false --max-tries=15 --retry-wait=15 --timeout=900 --connect-timeout=30 -s 1 --max-concurrent-downloads=1 --auto-file-renaming=false --allow-overwrite=true"

adl_oslr() {
    local url="$1" dir="$2" out="$3" name="${4:-$out}"
    mkdir -p "$dir"
    if [ -f "$dir/$out" ] && [ $(stat -c%s "$dir/$out" 2>/dev/null || echo 0) -gt 10485760 ]; then
        return
    fi
    env LD_LIBRARY_PATH="$LIBDIR" nohup $ARIA2 $AOPTS_OSLR \
        -d "$dir" -o "$out" "$url" >> "$LOGS/aria2_v10_oslr.log" 2>&1 &
}

# For HF downloads using huggingface-cli (handles redirects properly)
dl_hf() {
    local repo_id="$1" local_dir="$2" include_pattern="$3" name="${4:-$repo_id}"
    log ">> [HF] $name"
    mkdir -p "$(dirname "$local_dir")"
    if [ -d "$local_dir" ] && [ $(find "$local_dir" -type f 2>/dev/null | wc -l) -gt 5 ]; then
        log "   SKIP (exists)"
        return
    fi
    export HF_ENDPOINT=https://hf-mirror.com
    nohup bash -c '
        export HF_ENDPOINT=https://hf-mirror.com
        huggingface-cli download "'"$repo_id"'" \
            --repo-type dataset \
            --local-dir "'"$local_dir"'" \
            --resume-download \
            --max-workers 8 \
            '"$include_pattern"' \
            >> "'"$LOGS"'/aria2_v10_hf.log" 2>&1
        echo "[DONE] '"$name"' ($(date +%H:%M:%S))" >> "'"$LOGS"'/aria2_v10_hf.log"
    ' &
}

# ================================================================
# PHASE-A: AUDIO (OpenSLR via aria2c - PROVEN WORKING at ~3.4MB/s each)
# ================================================================
log "[A] ======== PHASE-A: AUDIO (OpenSLR aria2c) ========"

# --- A1a: Chinese Mandarin Dialogue ---
log "[A1a] Chinese Mandarin Dialogue"
adl_oslr "$OSLR/33/data_aishell.tgz"           "$RAW/a_a1_zh_dialogue" "aishell1.tgz"              "AISHELL-1"
adl_oslr "$OSLR/93/data_aishell3.tgz"          "$RAW/a_a1_zh_dialogue" "aishell3.tgz"               "AISHELL-3"
adl_oslr "$OSLR/111/train_L.tar.gz"            "$RAW/a_a1_zh_dialogue" "aishell4_train_L.tar.gz"     "AISHELL-4 L"
adl_oslr "$OSLR/111/train_M.tar.gz"            "$RAW/a_a1_zh_dialogue" "aishell4_train_M.tar.gz"     "AISHELL-4 M"
adl_oslr "$OSLR/111/train_S.tar.gz"            "$RAW/a_a1_zh_dialogue" "aishell4_train_S.tar.gz"     "AISHELL-4 S"
adl_oslr "$OSLR/111/test.tar.gz"               "$RAW/a_a1_zh_dialogue" "aishell4_test.tar.gz"         "AISHELL-4 test"
adl_oslr "$OSLR/18/data_thchs30.tgz"            "$RAW/a_a1_zh_dialogue" "thchs30.tgz"                 "THCHS-30"
adl_oslr "$OSLR/38/ST-CMDS-20170001_1-OS.tar.gz" "$RAW/a_a1_zh_dialogue" "freest_chinese.tar.gz"      "FreeST CN"
adl_oslr "$OSLR/47/primewords_md_2018_set1.tar.gz" "$RAW/a_a1_zh_dialogue" "primewords_chinese.tar.gz"  "Primewords CN"
adl_oslr "$OSLR/68/train_set.tar.gz"          "$RAW/a_a1_zh_dialogue" "magicdata_train.tar.gz"       "MagicData train"
adl_oslr "$OSLR/68/dev_set.tar.gz"             "$RAW/a_a1_zh_dialogue" "magicdata_dev.tar.gz"          "MagicData dev"
adl_oslr "$OSLR/68/test_set.tar.gz"            "$RAW/a_a1_zh_dialogue" "magicdata_test.tar.gz"         "MagicData test"
adl_oslr "$OSLR/87/mobvoi_hotword_dataset.tgz" "$RAW/a_a1_zh_dialogue" "mobvoi_hotwords.tgz"         "Mobvoi"

# --- A1b: English Dialogue ---
log "[A1b] English Dialogue"
adl_oslr "$OSLR/12/train-clean-100.tar.gz"    "$RAW/a_a1_en_dialogue" "ls_train-clean-100.tar.gz"     "LS clean100"
adl_oslr "$OSLR/12/train-clean-360.tar.gz"    "$RAW/a_a1_en_dialogue" "ls_train-clean-360.tar.gz"     "LS clean360"
adl_oslr "$OSLR/12/dev-clean.tar.gz"           "$RAW/a_a1_en_dialogue" "ls_dev-clean.tar.gz"            "LS dev-clean"
adl_oslr "$OSLR/12/dev-other.tar.gz"           "$RAW/a_a1_en_dialogue" "ls_dev-other.tar.gz"            "LS dev-other"
adl_oslr "$OSLR/12/test-clean.tar.gz"          "$RAW/a_a1_en_dialogue" "ls_test-clean.tar.gz"           "LS test-clean"
adl_oslr "$OSLR/12/test-other.tar.gz"          "$RAW/a_a1_en_dialogue" "ls_test-other.tar.gz"           "LS test-other"
adl_oslr "$OSLR/609/TED-LIUM-release3.tgz"     "$RAW/a_a1_en_dialogue" "tedlium_r3.tgz"                "TED-LIUM R3"
adl_oslr "$OSLR/39/LDC2006S37.tar.gz"          "$RAW/a_a1_en_dialogue" "cmu_arctic.tgz"                "CMU Arctic"

# --- A1c: Multilingual ---
log "[A1c] Multilingual Dialogue"
adl_oslr "$OSLR/40/zeroth_korean.tar.gz"       "$RAW/a_a1_multi_dialogue" "korean_zeroth.tar.gz"         "Korean Zeroth"
adl_oslr "$OSLR/97/KoreanReadSpeechCorpus.tar.gz" "$RAW/a_a1_multi_dialogue" "deeply_korean.tar.gz"       "Deeply Korean"
adl_oslr "$OSLR/95/thorsten-de_v02.tgz"         "$RAW/a_a1_multi_dialogue" "thorsten_de.tgz"             "German Thorsten"
adl_oslr "$OSLR/96/ruls_data.tar.gz"            "$RAW/a_a1_multi_dialogue" "ruls_russian.tar.gz"          "RuLS Russian"
adl_oslr "$OSLR/113/sound.tgz"                 "$RAW/a_a1_multi_dialogue" "seoul_corpus_sound.tgz"       "Seoul Corpus"
adl_oslr "$OSLR/67/tedx_spanish_corpus.tgz"     "$RAW/a_a1_multi_dialogue" "tedx_spanish.tar.gz"          "TEDx Spanish"
adl_oslr "$OSLR/108/AR.tgz"                     "$RAW/a_a1_multi_dialogue" "mediaspeech_AR.tgz"           "MediaSpeech AR"
adl_oslr "$OSLR/108/ES.tgz"                     "$RAW/a_a1_multi_dialogue" "mediaspeech_ES.tgz"           "MediaSpeech ES"
adl_oslr "$OSLR/108/FR.tgz"                     "$RAW/a_a1_multi_dialogue" "mediaspeech_FR.tgz"           "MediaSpeech FR"
adl_oslr "$OSLR/108/TR.tgz"                     "$RAW/a_a1_multi_dialogue" "mediaspeech_TR.tgz"           "MediaSpeech TR"
adl_oslr "$OSLR/58/pansori-tedxkr-corpus-1.0.tar.gz" "$RAW/a_a1_multi_dialogue" "pansori_tedxkr.tar.gz"    "Pansori TEDxKR"
for c in 0 1 2 3 4 5 6 7 8 9 a b c d e f; do
    adl_oslr "$OSLR/35/asr_javanese_${c}.zip" "$RAW/a_a1_multi_dialogue/voxforge" "jav_${c}.zip" "Jav ${c}"
done
for c in 0 1 2 3 4 5 6 7 8 9 a b c d e f; do
    adl_oslr "$OSLR/53/asr_bengali_${c}.zip"   "$RAW/a_a1_multi_dialogue/bengali" "ben_${c}.zip" "Ben ${c}"
done
adl_oslr "$OSLR/114/golos_opus.tar.gz"          "$RAW/a_a1_multi_dialogue" "golos_opus.tar.gz"            "Golos RU"
adl_oslr "$OSLR/114/kenlms.tar.gz"              "$RAW/a_a1_multi_dialogue" "golos_kenlms.tar.gz"           "Golos kenlms"
for f in bea_Angry bea_Neutral sam_Angry sam_Neutral jenie_Angry bea_Sleepy sam_Amused bea_Disgusted; do
    adl_oslr "$OSLR/115/${f}.tar.gz" "$RAW/a_a1_multi_dialogue/emov" "${f}.tar.gz" "EmoV ${f}"
done

# --- A2: TTS Parallel Data ---
log "[A2] TTS Parallel Data"
adl_oslr "$OSLR/60/train-clean-100.tar.gz"    "$RAW/a2_tts_parallel" "lt_train-clean-100.tar.gz"    "LT clean100"
adl_oslr "$OSLR/60/train-clean-360.tar.gz"    "$RAW/a2_tts_parallel" "lt_train-clean-360.tar.gz"    "LT clean360"
adl_oslr "$OSLR/60/train-other-500.tar.gz"     "$RAW/a2_tts_parallel" "lt_train-other-500.tar.gz"     "LT other500"
adl_oslr "$OSLR/60/dev-clean.tar.gz"           "$RAW/a2_tts_parallel" "lt_dev-clean.tar.gz"           "LT dev-clean"
adl_oslr "$OSLR/60/dev-other.tar.gz"           "$RAW/a2_tts_parallel" "lt_dev-other.tar.gz"           "LT dev-other"
adl_oslr "$OSLR/60/test-clean.tar.gz"          "$RAW/a2_tts_parallel" "lt_test-clean.tar.gz"          "LT test-clean"
adl_oslr "$OSLR/60/test-other.tar.gz"          "$RAW/a2_tts_parallel" "lt_test-other.tar.gz"          "LT test-other"
adl_oslr "$OSLR/82/cn-celeb_v2.tar.gz"           "$RAW/a2_tts_parallel" "cn_celeb_v2.tar.gz"            "CN-Celeb"
adl_oslr "$OSLR/13/RWCP.tar.gz"                  "$RAW/a2_tts_parallel" "RWCP_sound_scene.tar.gz"       "RWCP SoundScene"
adl_oslr "$OSLR/18/test-noise.tgz"               "$RAW/a2_tts_parallel" "thchs30_noise.tgz"             "THCHS Noise"

log "[A] Phase-A OSLR launched ($(date +%H:%M:%S))"


# ================================================================
# PHASE-A supplement: HiFi-TTS / MUSAN / ESC-50 via huggingface-cli
# ================================================================
log "[A-HF] Audio data via huggingface-cli..."

dl_hf "m-speech/hifi_tts"                    "$RAW/a2_tts_parallel/hifi_tts" ""                          "HiFi-TTS full"
dl_hf "speechbrain/musan"                     "$RAW/a2_tts_parallel/musan"      ""                       "MUSAN noise"
dl_hf "DBD-research-group/Polygon"            "$RAW/a3_music_env/polygon"     "*.wav"                  "Polygon music"


# ================================================================
# PHASE-B: TEXT DATA
# ================================================================
log "[B] ======== PHASE-B: TEXT DATA ========"

# B1: Wikipedia dumps (sequential via aria2c - PROVEN WORKING at ~2.2 MB/s)
log "[B-Wiki] Wikipedia dumps (sequential)"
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
        >> "$LOGS/aria2_v10_wiki.log" 2>&1
    log "<< [Wiki] $lang done ($(( $(stat -c%s "$wf" 2>/dev/null || echo 0) / 1048576 )) MB)"
    sleep 3
done
log "[B-Wiki] Wikipedia done ($(date +%H:%M:%S))"

# B2: HPLT 3.0 (MAIN text source - 300GB!) via huggingface-cli
log "[B-HPLT] HPLT 3.0 (primary text source)"
dl_hf "HPLT/hplt_3.0" "$RAW/b_text/hplt_3.0" "" "HPLT 3.0 full"

# B3: Other text sources via huggingface-cli
log "[B-More] Additional text datasets"
dl_hf "wikitext/wikitext-103-v1"             "$RAW/b_text/wikitext103"     "*.*"                   "WikiText-103"
dl_hf "allenai/c4"                            "$RAW/b_text/c4"              "en/*.json.gz"           "C4 (sample)"


# ================================================================
# PHASE-C: CODE DATA (via huggingface-cli)
# ================================================================
log "[C] ======== PHASE-C: CODE DATA ========"

# C1: The Stack v2 (main code source)
log "[C-TSv2] The Stack v2"
dl_hf "bigcode/the-stack-v2"                  "$RAW/c_code/the_stack_v2"     ""                      "The Stack v2 full"

# C2: RefineCode (cleaned code)
log "[C-RC] RefineCode"
dl_hf "NLP-BLOOM/refinecode"                  "$RAW/c_code/refinecode"       ""                      "RefineCode"

# C3: CodeParrot / CodeAlpaca
log "[C-CP] CodeParrot / CodeAlpaca"
dl_hf "loubnabob/codeparrot"                  "$RAW/c_code/codeparrot"       "*.jsonl*"              "CodeParrot"
dl_hf "SkyPilot/codealpaca"                   "$RAW/c_code/codealpaca"       "*.*"                   "CodeAlpaca"

# C4: Extra code benchmarks
log "[C-Extra] Code benchmarks"
dl_hf "openai/humaneval"                      "$RAW/c_code/humaneval"        "*.*"                   "HumanEval"
dl_hf "apps-codegen/apps"                     "$RAW/c_code/apps"             "test/*.*"              "APPS Test"


# ================================================================
# PHASE-D: DIALECTS (via huggingface-cli)
# ================================================================
log "[D] ======== PHASE-D: DIALECTS ========"

dl_hf "CZLC/CantoneseASR"                     "$RAW/d_dialects/cantonese_asr" ""                     "Cantonese ASR"
dl_hf "ASLP-lab/WenetSpeech-Chuan"            "$RAW/d_dialects/chuan"         ""                     "Wenet Sichuan"
dl_hf "mozilla-foundation/common_voice_17_0"  "$RAW/d_dialects/commonvoice"   "*zh_HK*.*"            "CV Hong Kong"
dl_hf "google/fleurs"                         "$RAW/d_dialects/fleurs"        "*zh*.*|*yue*.*"        "FLEURS Chinese dialects"


# ================================================================
# WAIT & STATUS
# ================================================================
log "[WAIT] All download managers launched, waiting 20s for startup..."
sleep 20

echo ""
echo "========== V10 FINAL STATUS =========="
echo "--- aria2c processes (OpenSLR+Wiki) ---"
ps aux | grep 'aria2c.*-d' | grep -v grep | wc -l
echo "--- python/huggingface processes ---"
ps aux | grep 'huggingface\|python.*download\|python.*snapshot' | grep -v grep | wc -l
echo ""
TOTAL=0; fc=0
for f in $(find "$RAW" -type f 2>/dev/null); do sz=$(stat -c%s "$f" 2>/dev/null||echo 0); TOTAL=$((TOTAL+sz)); fc=$((fc+1)); done
echo "Total on disk: $((TOTAL/1048576)) MB ($((TOTAL/1073741824)) GB) in $fc files"
echo ""
echo "--- Per-phase sizes ---"
du -sh "$RAW"/a_* "$RAW"/b_* "$RAW"/c_* "$RAW"/d_* 2>/dev/null | sort -rh
df -h NAS_VOLUME | tail -1
echo ""
echo "--- Active network connections ---"
ss -tnp 2>/dev/null | grep -E 'aria2c|python' | wc -l || echo "0"
log "=== V10 LAUNCHED ==="
'''

b64_script = base64.b64encode(SCRIPT.encode('utf-8')).decode('ascii')

print("[1/4] Uploading V10 script...")
run(f'mkdir -p "{DD}/logs"')
out, err = run(f'echo "{b64_script}" | base64 -d > "{DD}/download_v10_final.sh" && chmod +x "{DD}/download_v10_final.sh" && wc -c "{DD}/download_v10_final.sh"')
print(f"Script size: {out} bytes")

print("\n[2/4] Killing all V9 processes...")
run(r'''
pkill -9 -f 'aria2c.*-d' 2>/dev/null | grep -v 7748 || true
pkill -9 -f 'python.*huggingface' 2>/dev/null || true
sleep 3
echo "Killed. Remaining:"
ps aux | grep aria2c | grep -v grep | wc -l
''')

print("\n[3/4] Launching V10...")
out, err = run(f'nohup bash "{DD}/download_v10_final.sh" > "{DD}/logs/v10_launch.log" 2>&1 & echo PID=$!')
print(f"PID: {out}")

time.sleep(15)

print("\n[4/4] Verifying launch:")
out, err = run(r'''
echo "--- aria2c procs ---"
ps aux | grep 'aria2c.*-d' | grep -v grep | wc -l
echo "--- python/HF procs ---"
ps aux | grep -E 'huggingface|python.*download' | grep -v grep | wc -l
echo "--- Launch log (last 30 lines) ---"
tail -30 NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/v10_launch.log 2>/dev/null || echo "(no log yet)"
echo "--- Disk ---"
df -h NAS_VOLUME | tail -1
''')
print(out)

client.close()
print("\nV10 Final Fix launched!")
