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
ARIA2='NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c'
LIBDIR='NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib'
WIKI="https://dumps.wikimedia.org"

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOGS/aria2_v12.log"; }
log "=== V12: Fix Wiki(curl) + Verify HF progress ==="

# ============================================================
# FIX: Download Wikipedia with CURL instead of aria2c!
# ============================================================
log "[Wiki] Using CURL for Wikipedia (aria2c fails on wiki) ==="

BIG_WIKIS="en de fr es ja ru pt it ar hi ko zh vi th id sv cs pl tr uk he fa bn te nl eu el hu ka ms sw ca no fi da ro bg hr sk lt sl sr lv et af"
SMALL_WIKIS="is hy my ne pa ur az bs gl kk ky mn sq ta uz"

for lang in $BIG_WIKIS $SMALL_WIKIS; do
    wf="$RAW/b_text/wiki_${lang}.xml.bz2"
    if [ -f "$wf" ] && [ $(stat -c%s "$wf" 2>/dev/null || echo 0) -gt 1048576 ]; then
        continue
    fi
    log ">> [curl-Wiki] $lang"
    mkdir -p "$RAW/b_text"
    nohup bash -c '
        LANG="'"$lang"'"
        WF="'"$RAW"'/b_text/wiki_${LANG}.xml.bz2"
        LOGF="'"$LOGS"'/wiki_${LANG}.log"
        curl -k -L -C - -o "$WF" \
            "${WIKI}/${LANG}wiki/latest/${LANG}wiki-latest-pages-articles.xml.bz2" \
            > "$LOGF" 2>&1 \
        && echo "[DONE] wiki_$LANG $(stat -c%s "$WF" 2>/dev/null || echo 0) bytes ($(date +%H:%M:%S))" >> "'"$LOGS"'/aria2_v12.log" \
        || echo "[FAIL] wiki_$LANG ($(date +%H:%M:%S))" >> "'"$LOGS"'/aria2_v12.log"
    ' &
    sleep 1
done
log "[Wiki] All Wikipedia downloads launched via curl ($(date +%H:%M:%S))"


# ============================================================
# LAUNCH remaining HF downloads (if not yet running)
# ============================================================
log "[HF] Ensuring all HF datasets are downloading..."

dl_hf_bg() {
    local repo_id="$1" local_dir="$2" name="${3:-$repo_id}"
    mkdir -p "$local_dir"
    if [ -d "$local_dir" ] && [ $(find "$local_dir" -type f 2>/dev/null | wc -l) -gt 10 ]; then
        return
    fi
    log ">> [HF] $name"
    nohup bash -c '
        export PATH="$HOME/.local/bin:$PATH"
        export HF_ENDPOINT=https://hf-mirror.com
        hf download "'"$repo_id"'" --repo-type dataset --local-dir "'"$local_dir"'" --resume-download >> "'"$LOGS"'/aria2_v12_hf.log" 2>&1
        echo "[DONE] '"$name"' ($(date +%H:%M:%S))" >> "'"$LOGS"'/aria2_v12_hf.log"
    ' &
}

dl_hf_bg "HPLT/hplt_3.0"           "$RAW/b_text/hplt_3.0"         "HPLT 3.0"
dl_hf_bg "wikitext/wikitext-103-v1" "$RAW/b_text/wikitext103"      "WikiText-103"
dl_hf_bg "allenai/c4"              "$RAW/b_text/c4"                "C4"
dl_hf_bg "m-speech/hifi_tts"       "$RAW/a2_tts_parallel/hifi_tts" "HiFi-TTS"
dl_hf_bg "speechbrain/musan"       "$RAW/a2_tts_parallel/musan"     "MUSAN"
dl_hf_bg "mozilla-foundation/common_voice_17_0" "$RAW/d_dialects/commonvoice" "CommonVoice17"
dl_hf_bg "google/fleurs"            "$RAW/d_dialects/fleurs"          "FLEURS"
dl_hf_bg "CZLC/CantoneseASR"        "$RAW/d_dialects/cantonese_asr"  "CantoneseASR"
dl_hf_bg "ASLP-lab/WenetSpeech-Chuan" "$RAW/d_dialects/chuan"         "WenetChuan"

log "[HF] All HF launch checks done ($(date +%H:%M:%S))"

sleep 15

echo ""
echo "========== V12 STATUS =========="
echo "--- curl Wiki processes ---"
ps aux | grep 'curl.*wiki' | grep -v grep | wc -l
echo "--- hf download processes ---"
ps aux | grep 'hf download' | grep -v grep | wc -l
echo ""
echo "--- Phase sizes ---"
du -sh "$RAW"/a_* "$RAW"/b_* "$RAW"/c_* "$RAW"/d_* 2>/dev/null | sort -rh
echo ""
TOTAL=0; fc=0
for f in $(find "$RAW" -type f 2>/dev/null); do sz=$(stat -c%s "$f" 2>/dev/null||echo 0); TOTAL=$((TOTAL+sz)); fc=$((fc+1)); done
echo "Total: $((TOTAL/1048576)) MB ($((TOTAL/1073741824)) GB) in $fc files"
df -h NAS_VOLUME | tail -1
log "=== V12 DONE ==="
'''

b64_script = base64.b64encode(SCRIPT.encode('utf-8')).decode('ascii')

print("[1/2] Uploading V12...")
run(f'mkdir -p "{DD}/logs"')
out, err = run(f'echo "{b64_script}" | base64 -d > "{DD}/download_v12_fix.sh" && chmod +x "{DD}/download_v12_fix.sh"')
print(f"Upload OK")

print("\n[2/2] Launching V12...")
out, err = run(f'nohup bash "{DD}/download_v12_fix.sh" > "{DD}/logs/v12_launch.log" 2>&1 & echo PID=$!')
print(f"PID: {out}")

time.sleep(18)
print("\nVerifying:")
out, err = run(r'''
export PATH="$HOME/.local/bin:$PATH"
echo "--- Processes ---"
echo "curl wiki: $(ps aux | grep 'curl.*wiki' | grep -v grep | wc -l)"
echo "hf download: $(ps aux | grep 'hf download' | grep -v grep | wc -l)"
echo ""
echo "--- Launch log (last 25 lines) ---"
tail -25 NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/v12_launch.log 2>/dev/null
echo ""
echo "--- The Stack v2 progress (key code dataset) ---"
ls NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/the_stack_v2/ 2>/dev/null | head -10 || echo "(empty)"
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/the_stack_v2/ 2>/dev/null
echo ""
echo "--- HPLT 3.0 progress (key text dataset) ---"
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/hplt_3.0/ 2>/dev/null
ls NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/hplt_3.0/ 2>/dev/null | head -8 || echo "(empty)"
''')
print(out)

client.close()
print("\nV12 launched!")
