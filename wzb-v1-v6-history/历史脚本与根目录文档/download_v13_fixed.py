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

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOGS/aria2_v13.log"; }
log "=== V13: ALL BUGS FIXED ==="

# ============================================================
# FIX 1: Wikipedia with CORRECT URL expansion (no nested quote issue)
# Using --max-time 0 (no timeout) + background per file
# ============================================================
log "[Wiki] Wikipedia via curl (FIXED url expansion) ==="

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

for lang in $BIG_WIKIS; do
    download_wiki "$lang"
done
for lang in $SMALL_WIKIS; do
    download_wiki "$lang"
done
log "[Wiki] All Wiki curls launched ($(date +%H:%M:%S))"


# ============================================================
# FIX 2: HF downloads WITHOUT --resume-download (not valid option!)
# FIX 3: The Stack v2 needs approval -> try alternative approach
# ============================================================
log "[HF] HF datasets (fixed options) ==="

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
        hf download "'"$repo_id"'" --repo-type dataset --local-dir "'"$local_dir"'" >> "'"$LOGS"'/aria2_v13_hf.log" 2>&1
        echo "[DONE] '"$name"' ($(date +%H:%M:%S))" >> "'"$LOGS"'/aria2_v13_hf.log"
    ' &
}

# These should work without special approval:
dl_hf "HPLT/hplt_3.0"           "$RAW/b_text/hplt_3.0"         "HPLT 3.0"
dl_hf "wikitext/wikitext-103-v1" "$RAW/b_text/wikitext103"      "WikiText-103"
dl_hf "allenai/c4"              "$RAW/b_text/c4"                "C4"
dl_hf "m-speech/hifi_tts"       "$RAW/a2_tts_parallel/hifi_tts" "HiFi-TTS"
dl_hf "speechbrain/musan"       "$RAW/a2_tts_parallel/musan"     "MUSAN"
dl_hf "karoldvl/ESC-50"         "$RAW/a3_music_env/esc50"        "ESC-50"
dl_hf "mozilla-foundation/common_voice_17_0" "$RAW/d_dialects/commonvoice" "CommonVoice17"
dl_hf "google/fleurs"            "$RAW/d_dialects/fleurs"          "FLEURS"
dl_hf "CZLC/CantoneseASR"        "$RAW/d_dialects/cantonese_asr"  "CantoneseASR"
dl_hf "ASLP-lab/WenetSpeech-Chuan" "$RAW/d_dialects/chuan"         "WenetChuan"
dl_hf "loubnabob/codeparrot"     "$RAW/c_code/codeparrot"         "CodeParrot"
dl_hf "SkyPilot/codealpaca"      "$RAW/c_code/codealpaca"          "CodeAlpaca"
dl_hf "openai/humaneval"         "$RAW/c_code/humaneval"           "HumanEval"
dl_hf "apps-codegen/apps"        "$RAW/c_code/apps"                "APPS Test"

# The Stack v2 needs APPROVAL - try anyway but expect failure
log ">> [HF] The Stack v2 (may need HF approval)"
nohup bash -c '
    export PATH="$HOME/.local/bin:$PATH"
    export HF_ENDPOINT=https://hf-mirror.com
    hf download "bigcode/the-stack-v2" --repo-type dataset \
        --local-dir "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/the_stack_v2" \
        >> "'"$LOGS"'/aria2_v13_stackv2.log" 2>&1
    echo "[DONE] TheStack v2 ($(date +%H:%M:%S))" >> "'"$LOGS"'/aria2_v13_hf.log"
' &

# Also try RefineCode
dl_hf "NLP-BLOOM/refinecode"       "$RAW/c_code/refinecode"          "RefineCode"

log "[HF] All HF launched ($(date +%H:%M:%S))"


# ============================================================
# STATUS after 20s
# ============================================================
sleep 20
echo ""
echo "========== V13 STATUS =========="
echo "--- curl wiki procs ---"
ps aux | grep 'curl.*wiki' | grep -v grep | wc -l
echo "--- hf procs ---"
ps aux | grep 'hf download' | grep -v grep | wc -l
echo ""
echo "--- Growing files (last 2 min) ---"
find $RAW -type f -mmin -2 -size +1048576 2>/dev/null | while IFS= read -r f; do
    sz=$(stat -c%s "$f")
    printf "%10d MB  %s\n" $((sz/1048576)) "$(echo $f|sed 's|$RAW||')"
done | sort -rn | head -15
echo ""
du -sh $RAW/a_* $RAW/b_* $RAW/c_* $RAW/d_* 2>/dev/null | sort -rh
df -h NAS_VOLUME | tail -1
log "=== V13 DONE ==="
'''

b64_script = base64.b64encode(SCRIPT.encode('utf-8')).decode('ascii')

print("[1/2] Uploading V13...")
run(f'mkdir -p "{DD}/logs"')
out, err = run(f'echo "{b64_script}" | base64 -d > "{DD}/download_v13_fixed.sh" && chmod +x "{DD}/download_v13_fixed.sh"')

print("\n[2/2] Launching V13...")
out, err = run(f'nohup bash "{DD}/download_v13_fixed.sh" > "{DD}/logs/v13_launch.log" 2>&1 & echo PID=$!')
print(f"PID: {out}")

time.sleep(22)

print("\nStatus:")
out, err = run(r'''
export PATH="$HOME/.local/bin:$PATH"
echo "curl: $(ps aux | grep 'curl.*wiki' | grep -v grep | wc -l)"
echo "hf:   $(ps aux | grep 'hf download' | grep -v grep | wc -l)"
echo ""
tail -20 NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/v13_launch.log 2>/dev/null
echo ""
echo "=== Check wiki_en is actually growing ==="
F=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/wiki_en.xml.bz2
if [ -f "$F" ]; then echo "$(stat -c%s "$F") bytes ($(( $(stat -c%s "$F") / 1048576 )) MB)"; else echo "NOT FOUND"; fi
''')
print(out)

client.close()
