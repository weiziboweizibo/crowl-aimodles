import paramiko, time

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=60):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

out, err = run(r'''
export PATH="$HOME/.local/bin:$PATH"
export HF_ENDPOINT=https://hf-mirror.com

RAW="NAS_VOLUME/科研素材/v42_infinite_dataset/raw/raw"
LOGS="NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs"

echo "=== LAUNCHING ALL BLOCKED HF DATASETS NOW ==="

dl() {
    local repo="$1" dir="$2" name="${3:-$repo}"
    mkdir -p "$dir"
    if [ -d "$dir" ] && [ $(find "$dir" -type f 2>/dev/null | wc -l) -gt 5 ]; then
        echo "  SKIP $name (already has data)"
        return
    fi
    echo "  >> LAUNCHING: $name -> $dir"
    nohup bash -c '
        export PATH="$HOME/.local/bin:$PATH"
        export HF_ENDPOINT=https://hf-mirror.com
        hf download "'"$repo"'" --repo-type dataset --local-dir "'"$dir"'" >> "'"$LOGS"'/aria2_v15b_hf.log" 2>&1
        echo "[DONE] '"$name"' ($(date +%H:%M:%S))" >> "'"$LOGS"'/aria2_v15b_hf.log"
    ' >/dev/null 2>&1 &
}

# All V15 corrected repos:
dl "ashraq/esc50"                              "$RAW/a3_music_env/esc50"                    "ESC-50"
dl "MikhailT/hifi-tts"                          "$RAW/a2_tts_parallel/hifi_tts_new"           "HiFi-TTS"
dl "HuggingFaceH4/CodeAlpaca_20K"               "$RAW/c_code/codealpaca_fix"               "CodeAlpaca"
dl "OpenCoder-LLM/RefineCode-code-corpus-meta"   "$RAW/c_code/refinecode_fix"               "RefineCode"
dl "longmaodata/Cantonese-ASR"                   "$RAW/d_dialects/cantonese_asr_fix"          "CantoneseASR"
dl "HPLT/HPLT3.0"                               "$RAW/b_text/hplt_3.0"                       "HPLT3.0"
dl "wikitext/wikitext-103-v1"                     "$RAW/b_text/wikitext103"                    "WikiText103"
dl "loubnabob/codeparrot"                         "$RAW/c_code/codeparrot"                     "CodeParrot"
dl "openai/humaneval"                             "$RAW/c_code/humuneval"                      "HumanEval"
dl "apps-codegen/apps"                            "$RAW/c_code/apps"                           "APPS Test"
dl "mozilla-foundation/common_voice_17_0"          "$RAW/d_dialects/commonvoice"              "CommonVoice17"

sleep 5
echo ""
echo "=== VERIFY: active hf download processes ==="
ps aux | grep 'hf download' | grep -v grep | wc -l
echo "total hf procs running"
echo ""
ps aux | grep 'hf download' | grep -v grep | awk '{printf "  PID=%s CPU=%s%% CMD=%s\n",$2,$3,$11}'
''')
print(out)
if err:
    print("STDERR:", err)
client.close()
