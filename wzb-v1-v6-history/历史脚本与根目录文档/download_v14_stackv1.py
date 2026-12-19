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
export PATH="$HOME/.local/bin:$PATH"
export HF_ENDPOINT=https://hf-mirror.com

RAW="NAS_VOLUME/科研素材/v42_infinite_dataset/raw"
LOGS="NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs"
WIKI="https://dumps.wikimedia.org"

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOGS/aria2_v14.log"; }
log "=== V14: The Stack v1 (replaces v2) + all fixes ==="

# Kill any old stack-v2 downloads first
pkill -f 'the-stack-v2' 2>/dev/null || true

# ============================================================
# Wikipedia via curl (FIXED url expansion)
# ============================================================
log "[Wiki] Wikipedia via curl ==="
download_wiki() {
    local lang="$1"
    local wf="$RAW/b_text/wiki_${lang}.xml.bz2"
    if [ -f "$wf" ] && [ $(stat -c%s "$wf" 2>/dev/null || echo 0) -gt 1048576 ]; then
        return
    fi
    log ">> [Wiki] $lang"
    mkdir -p "$RAW/b_text"
    curl -k -L -C - -o "$wf" \
        "${WIKI}/${lang}wiki/latest/${lang}wiki-latest-pages-articles.xml.bz2" \
        >> "$LOGS/wiki_${lang}.log" 2>&1 &
}
BIG_WIKIS="en de fr es ja ru pt it ar hi ko zh vi th id sv cs pl tr uk he fa bn te nl eu el hu ka ms sw ca no fi da ro bg hr sk lt sl sr lv et af"
SMALL_WIKIS="is hy my ne pa ur az bs gl kk ky mn sq ta uz"
for lang in $BIG_WIKIS; do download_wiki "$lang"; done
for lang in $SMALL_WIKIS; do download_wiki "$lang"; done
log "[Wiki] Launched ($(date +%H:%M:%S))"


# ============================================================
# HF downloads (WITHOUT --resume-download option)
# ============================================================
log "[HF] HF datasets ==="
dl_hf() {
    local repo_id="$1" local_dir="$2" name="${3:-$repo_id}"
    mkdir -p "$local_dir"
    if [ -d "$local_dir" ] && [ $(find "$local_dir" -type f 2>/dev/null | wc -l) -gt 10 ]; then
        return
    fi
    log ">> [HF] $name"
    nohup bash -c '
        export PATH="$HOME/.local/bin:$PATH"
        export HF_ENDPOINT=https://hf-mirror.com
        hf download "'"$repo_id"'" --repo-type dataset --local-dir "'"$local_dir"'" >> "'"$LOGS"'/aria2_v14_hf.log" 2>&1
        echo "[DONE] '"$name"' ($(date +%H:%M:%S))" >> "'"$LOGS"'/aria2_v14_hf.log"
    ' &
}

# --- Phase-B Text ---
dl_hf "HPLT/hplt_3.0"           "$RAW/b_text/hplt_3.0"         "HPLT 3.0"
dl_hf "wikitext/wikitext-103-v1" "$RAW/b_text/wikitext103"      "WikiText-103"
dl_hf "allenai/c4"              "$RAW/b_text/c4"                "C4"

# --- Phase-A Audio (HF) ---
dl_hf "m-speech/hifi_tts"       "$RAW/a2_tts_parallel/hifi_tts" "HiFi-TTS"
dl_hf "speechbrain/musan"       "$RAW/a2_tts_parallel/musan"     "MUSAN"
dl_hf "karoldvl/ESC-50"         "$RAW/a3_music_env/esc50"        "ESC-50"

# --- Phase-C CODE: THE STACK v1 (replaces v2!) ---
log "[HF] *** The Stack v1 (NOT v2 - v2 requires approval) ***"
dl_hf "bigcode/the-stack"        "$RAW/c_code/the_stack_v1"       "The Stack v1 (350+ langs)"
dl_hf "NLP-BLOOM/refinecode"     "$RAW/c_code/refinecode"          "RefineCode"
dl_hf "loubnabob/codeparrot"     "$RAW/c_code/codeparrot"          "CodeParrot"
dl_hf "SkyPilot/codealpaca"      "$RAW/c_code/codealpaca"           "CodeAlpaca"
dl_hf "openai/humaneval"         "$RAW/c_code/humaneval"            "HumanEval"
dl_hf "apps-codegen/apps"        "$RAW/c_code/apps"                 "APPS Test"

# --- Phase-D Dialects ---
dl_hf "mozilla-foundation/common_voice_17_0" "$RAW/d_dialects/commonvoice" "CommonVoice17"
dl_hf "google/fleurs"            "$RAW/d_dialects/fleurs"             "FLEURS"
dl_hf "CZLC/CantoneseASR"        "$RAW/d_dialects/cantonese_asr"      "CantoneseASR"
dl_hf "ASLP-lab/WenetSpeech-Chuan" "$RAW/d_dialects/chuan"              "WenetChuan"

log "[HF] All launched ($(date +%H:%M:%S))"


sleep 15
echo ""
echo "========== V14 STATUS =========="
echo "curl wiki: $(ps aux | grep 'curl.*wiki' | grep -v grep | wc -l)"
echo "hf dl:      $(ps aux | grep 'hf download' | grep -v grep | wc -l)"
echo ""
echo "--- Key datasets ---"
echo "The Stack v1:"
du -sh $RAW/c_code/the_stack_v1/ 2>/dev/null || echo "(not started)"
ls $RAW/c_code/the_stack_v1DATA_ROOT/ 2>/dev/null | head -8 || echo "(empty)"
echo ""
du -sh $RAW/a_* $RAW/b_* $RAW/c_* $RAW/d_* 2>/dev/null | sort -rh | head -12
df -h NAS_VOLUME | tail -1
log "=== V14 DONE ==="
'''

b64_script = base64.b64encode(SCRIPT.encode('utf-8')).decode('ascii')

print("[1/2] Uploading V14...")
run(f'mkdir -p "{DD}/logs"')
out, err = run(f'echo "{b64_script}" | base64 -d > "{DD}/download_v14_stackv1.sh" && chmod +x "{DD}/download_v14_stackv1.sh"')

print("\n[2/2] Launching V14...")
# Kill old processes first
run(r'pkill -f "hf download.*the-stack-v2" 2>/dev/null; sleep 1')
out, err = run(f'nohup bash "{DD}/download_v14_stackv1.sh" > "{DD}/logs/v14_launch.log" 2>&1 & echo PID=$!')
print(f"PID: {out}")

time.sleep(18)

print("\nStatus:")
out, err = run(r'''
export PATH="$HOME/.local/bin:$PATH"
echo "curl: $(ps aux | grep curl | grep wiki | grep -v grep | wc -l)"
echo "hf:   $(ps aux | grep 'hf download' | grep -v grep | wc -l)"
echo ""
tail -15 NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/v14_launch.log 2>/dev/null
echo ""
echo "=== The Stack v1 test ==="
timeout 10 hf download bigcode/the-stack --repo-type dataset \
    --local-dir /tmp/test_stack_v1_real \
    --include "data/python/train/*.parquet" \
    2>&1 | tail -5
echo "exit: $?"
ls /tmp/test_stack_v1_realDATA_ROOT/python/ 2>/dev/null | head -5 || echo "(empty or not started)"
''')
print(out)

client.close()
print("\nV14 with The Stack v1 launched!")
