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
OSLR="https://openslr.org/resources"

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOGS/aria2_v15.log"; }
log "=== V15 COMPREHENSIVE FIX ALL ISSUES ==="

# ============================================================
# STEP 0: Clean up error files
# ============================================================
log "[0] Cleaning up error files..."

# Delete 169-byte Wikipedia HTML error pages
find "$RAW/b_text" -name "wiki_*.bz2" -size -1000 -exec rm -f {} \; 2>/dev/null
log "    Deleted small wiki error files"

# Kill stuck/failed hf processes (keep C4 and FLEURS which are working!)
for pid in $(ps aux | grep 'hf download' | grep -v grep | awk '{print $2}'); do
    cmdline=$(cat /proc/$pid/cmdline 2>/dev/null | tr '\0' ' ')
    # Keep C4 and fleurs (they are downloading fast!)
    if echo "$cmdline" | grep -q "allenai/c4\|google/fleurs\|bigcode/the-stack"; then
        log "    KEEPING PID=$pid ($cmdline)"
    else
        kill $pid 2>/dev/null
        log "    KILLED PID=$pid ($cmdline)"
    fi
done

# Kill all curl wiki processes (will restart with proper delay)
pkill -f 'curl.*wiki.*bz2' 2>/dev/null || true
sleep 2


# ============================================================
# STEP 1: Wikipedia with PROPER delay (fix 429)
# ============================================================
log "[1] Wikipedia downloads (sequential with 30s delay to avoid 429) ==="

download_wiki_fixed() {
    local lang="$1"
    local wf="$RAW/b_text/wiki_${lang}.xml.bz2"
    if [ -f "$wf" ] && [ $(stat -c%s "$wf" 2>/dev/null || echo 0) -gt 1048576 ]; then
        return
    fi
    log ">> [Wiki] $lang"
    mkdir -p "$RAW/b_text"
    # Use curl with retry, max 5 attempts, 30s between retries
    for attempt in 1 2 3 4 5; do
        HTTP_CODE=$(curl -k -L -s -o "$wf" -w "%{http_code}" --max-time 600 \
            "${WIKI}/${lang}wiki/latest/${lang}wiki-latest-pages-articles.xml.bz2" \
            2>> "$LOGS/wiki_${lang}_err.log")
        SIZE=$(stat -c%s "$wf" 2>/dev/null || echo 0)
        if [ "$HTTP_CODE" = "200" ] && [ "$SIZE" -gt 1048576 ]; then
            log "<< [Wiki] $lang OK ($((SIZE/1048576)) MB)"
            return
        fi
        log "    attempt $attempt failed (HTTP=$HTTP_CODE SIZE=$SIZE), retrying in 30s..."
        rm -f "$wf"
        sleep 30
    done
    log "!! [Wiki] $lang FAILED after 5 attempts"
}

BIG_WIKIS="en de fr es ja ru pt it ar hi ko zh vi th id sv cs pl tr uk he fa bn te nl eu el hu ka ms sw ca no fi da ro bg hr sk lt sl sr lv et af"
SMALL_WIKIS="is hy my ne pa ur az bs gl kk ky mn sq ta uz"

for lang in $BIG_WIKIS; do
    download_wiki_fixed "$lang"
done
for lang in $SMALL_WIKIS; do
    download_wiki_fixed "$lang"
done
log "[1] Wikipedia launch complete ($(date +%H:%M:%S))"


# ============================================================
# STEP 2: HF datasets with CORRECTED repo IDs
# ============================================================
log "[2] HF datasets (CORRECTED repo IDs) ==="

dl_hf_fix() {
    local repo_id="$1" local_dir="$2" name="${3:-$repo_id}"
    mkdir -p "$local_dir"
    if [ -d "$local_dir" ] && [ $(find "$local_dir" -type f 2>/dev/null | wc -l) -gt 10 ]; then
        log "   SKIP $name (exists, $(find "$local_dir" -type f | wc -l) files)"
        return
    fi
    log ">> [HF] $name"
    nohup bash -c '
        export PATH="$HOME/.local/bin:$PATH"
        export HF_ENDPOINT=https://hf-mirror.com
        hf download "'"$repo_id"'" --repo-type dataset --local-dir "'"$local_dir"'" >> "'"$LOGS"'/aria2_v15_hf.log" 2>&1
        echo "[DONE] '"$name"' ($(date +%H:%M:%S))" >> "'"$LOGS"'/aria2_v15_hf.log"
    ' &
}

# --- Phase-B Text (CORRECTED) ---
dl_hf_fix "HPLT/HPLT3.0"              "$RAW/b_text/hplt_3.0"           "HPLT 3.0 (FIXED ID!)"
dl_hf_fix "wikitext/wikitext-103-v1"     "$RAW/b_text/wikitext103"        "WikiText-103"
# C4 already downloading, skip

# --- Phase-A Audio (CORRECTED IDs) ---
dl_hf_fix "ashraq/esc50"                "$RAW/a3_music_env/esc50"          "ESC-50 (FIXED!)"
dl_hf_fix "MikhailT/hifi-tts"            "$RAW/a2_tts_parallel/hifi_tts_new"  "HiFi-TTS (FIXED!)"
# musan not on HF → use OpenSLR (already downloaded as part of Phase-A)

# --- Phase-C Code (CORRECTED IDs) ---
# The Stack v1 already downloading (keep it)
dl_hf_fix "HuggingFaceH4/CodeAlpaca_20K" "$RAW/c_code/codealpaca_fix"      "CodeAlpaca (FIXED!)"
dl_hf_fix "OpenCoder-LLM/RefineCode-code-corpus-meta" "$RAW/c_code/refinecode_fix" "RefineCode (FIXED!)"
# HumanEval + APPS already launched, check later

# --- Phase-D Dialects (CORRECTED IDs) ---
dl_hf_fix "longmaodata/Cantonese-ASR"      "$RAW/d_dialects/cantonese_asr_fix" "Cantonese ASR (FIXED!)"
# WenetSpeech-Chuan not on HF → skip (use alternative later)
# CommonVoice17 + FLEURS already downloading well


# ============================================================
# STEP 3: Verify running downloads still alive
# ============================================================
log "[3] Verifying existing downloads ==="
# Check C4
if ! ps aux | grep -q '[a]llenai/c4'; then
    dl_hf_fix "allenai/c4" "$RAW/b_text/c4" "C4 (restart)"
fi
# Check FLEURS
if ! ps aux | grep -q '[g]oogle/fleurs'; then
    dl_hf_fix "google/fleurs" "$RAW/d_dialects/fleurs" "FLEURS (restart)"
fi
# Check The Stack v1
if ! ps aux | grep -q '[b]igcode/the-stack'; then
    dl_hf_fix "bigcode/the-stack" "$RAW/c_code/the_stack_v1" "The Stack v1 (restart)"
fi


sleep 20
echo ""
echo "========== V15 STATUS =========="
echo "--- Active processes ---"
echo "curl Wiki: $(ps aux | grep 'curl.*wiki' | grep -v grep | wc -l)"
echo "hf dl:      $(ps aux | grep 'hf download' | grep -v grep | wc -l)"
echo ""
echo "--- HF process details ---"
ps aux | grep 'hf download' | grep -v grep | awk '{printf "  PID=%s CPU=%s%% CMD=%.80s\n",$2,$3,$11" "$12" "$13}'
echo ""
du -sh "$RAW"/a_* "$RAW"/b_* "$RAW"/c_* "$RAW"/d_* 2>/dev/null | sort -rh
df -h NAS_VOLUME | tail -1
log "=== V15 LAUNCHED ==="
'''

b64_script = base64.b64encode(SCRIPT.encode('utf-8')).decode('ascii')

print("[1/3] Uploading V15...")
run(f'mkdir -p "{DD}/logs"')
out, err = run(f'echo "{b64_script}" | base64 -d > "{DD}/download_v15_allfix.sh" && chmod +x "{DD}/download_v15_allfix.sh"')

print("\n[2/3] Launching V15...")
out, err = run(f'nohup bash "{DD}/download_v15_allfix.sh" > "{DD}/logs/v15_launch.log" 2>&1 & echo PID=$!')
print(f"PID: {out}")

time.sleep(22)

print("\n[3/3] Verifying:")
out, err = run(r'''
export PATH="$HOME/.local/bin:$PATH"
echo "curl Wiki: $(ps aux | grep 'curl.*wiki' | grep -v grep | wc -l)"
echo "hf dl:      $(ps aux | grep 'hf download' | grep -v grep | wc -l)"
echo ""
tail -20 NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/v15_launch.log 2>/dev/null
echo ""
echo "=== Fixed datasets check ==="
for d in esc50 hifi_tts_new codealpaca_fix refinecode_fix cantonese_asr_fix hplt_3.0; do
    p="NAS_VOLUME/科研素材/v42_infinite_dataset/raw/$d"
    if [ -d "$p" ]; then
        sz=$(du -sh "$p" 2>/dev/null | awk '{print $1}')
        fc=$(find "$p" -type f 2>/dev/null | wc -l)
        echo "  $d : $sz ($fc files)"
    else
        echo "  $d : NOT CREATED"
    fi
done
''')
print(out)

client.close()
print("\nV15 All-Fix deployed!")
