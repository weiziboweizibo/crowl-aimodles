import paramiko
import base64
import time

NAS_IP = "REDACTED_NAS_HOST"
NAS_USER = "REDACTED_USER"
NAS_PASS = "REDACTED_PASSWORD"

def ssh(cmd, t=60):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(NAS_IP, username=NAS_USER, password=NAS_PASS, timeout=t)
    i, o, e = c.exec_command(cmd, timeout=t)
    out = o.read().decode('utf-8', errors='replace')
    err = e.read().decode('utf-8', errors='replace')
    c.close()
    return out, err

# 简化版脚本：直接用 hf download CLI，不用Python heredoc
script = r'''#!/bin/bash
export PATH="/usr/bin:/bin:$HOME/.local/bin:$PATH"
export HF_ENDPOINT="https://hf-mirror.com"
export PYTHONUNBUFFERED=1

RAW="NAS_VOLUME/科研素材/v42_infinite_dataset/raw"
LOGDIR="NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs"
mkdir -p "$LOGDIR"

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOGDIR/dl_v3.log"; }

log "=========================================="
log "  DOWNLOAD v3.0 - hf download CLI direct"
log "=========================================="

pkill -f 'hf download' 2>/dev/null || true
sleep 1

launch() {
    local repo="$1" local_dir="$2" name="$3"
    mkdir -p "$local_dir"
    log "[LAUNCH] $name ($repo)"
    nohup bash -c '
        export PATH="/usr/bin:/bin:$HOME/.local/bin:$PATH"
        export HF_ENDPOINT="https://hf-mirror.com"
        export PYTHONUNBUFFERED=1
        echo "[START] '"$name"' ($(date +%H:%M:%S))" >> "'"$LOGDIR"'/hf_'"$name"'.log"
        python3 -m hf download "'"$repo"'" --repo-type dataset --local-dir "'"$local_dir"'" \
            --resume-download >> "'"$LOGDIR"'/hf_'"$name"'.log" 2>&1
        RC=$?
        echo "[EXIT] '"$name"' RC=$RC ($(date +%H:%M:%S))" >> "'"$LOGDIR"'/hf_'"$name"'.log"
    ' &
    sleep 1
}

log "[1/4] TEXT..."
launch "HPLT/HPLT3.0"              "$RAW/b_text/hplt_3.0"      "hplt30"
launch "wikitext/wikitext-103-v1"   "$RAW/b_text/wikitext103"   "wikitext103"
launch "deepmind/pg19"             "$RAW/b_text/pg19"          "pg19"

log "[2/4] CODE..."
launch "bigcode/the-stack"         "$RAW/c_code/the_stack_v1"  "thestack"
launch "HuggingFaceH4/CodeAlpaca_20K" "$RAW/c_code/codealpaca"  "codealpaca"
launch "openai/openai-humaneval"    "$RAW/c_code/humaneval"     "humaneval"
launch "codeparrot/apps"            "$RAW/c_code/apps"          "apps"
launch "OpenCoder-LLM/RefineCode-code-corpus-meta" "$RAW/c_code/refinecode" "refinecode"

log "[3/4] DIALECT..."
launch "longmaodata/Cantonese-ASR"           "$RAW/d_dialects/cantonese_asr"  "cantoasr"
launch "mozilla-foundation/common_voice_17_0" "$RAW/d_dialects/commonvoice"   "cv17"

log "[4/4] Wikipedia missing..."
dwiki() {
    local lang="$1"
    local wf="$RAW/b_text/wiki_${lang}.xml.bz2"
    [ -f "$wf" ] && [ "$(stat -c%s "$wf" 2>/dev/null || echo 0)" -gt 1048576 ] && return 0
    log "[Wiki] $lang"
    (curl -k -L -o "$wf" --max-time 600 \
        "https://dumps.wikimedia.org/${lang}wiki/latest/${lang}wiki-latest-pages-articles.xml.bz2" \
        && log "[Wiki] OK $lang") &
}
for lang in de fr es ja ru pt it ar hi ko zh vi th id sv cs pl tr uk he fa bn te nl eu el hu ka ms sw ca no fi da ro bg hr sk lt sl sr lv et af; do dwiki "$lang"; done
sleep 2

log ""
log "=== LAUNCH DONE ==="
sleep 3
ps aux | grep '[p]ython\|[h]f' | grep -v grep | wc -l | xargs -I{} echo "  procs: {}"
du -sh "$RAW"/b_text "$RAW"/c_code "$RAW"/d_dialects 2>/dev/null | sort -rh
df -h NAS_VOLUME/ | tail -1
'''

encoded = base64.b64encode(script.encode('utf-8')).decode('ascii')

print("上传v3脚本...")
out, _ = ssh(f"""echo '{encoded}' | base64 -d > /REDACTED_HOME/dlv3.sh && chmod +x /REDACTED_HOME/dlv3.sh && echo OK""", t=15)
print(out.strip())

print("\n执行...")
try:
    out, _ = ssh("bash /REDACTED_HOME/dlv3.sh", t=60)
    print(out)
except Exception as e:
    print(f"(执行超时-正常, 后台进程在运行) {e}")

time.sleep(10)

print("\n=== 验证 ===")
out, _ = ssh(r"""
echo "--- 日志 ---"
tail -20 NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/dl_v3.log 2>/dev/null
echo ""
echo "--- 进程 ---"
ps aux | grep -E '[p]ython|[h]f.*download' | grep -v grep | head -15
echo ""
echo "--- 各HF日志 ---"
for f in $(ls -t NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/hf_*.log 2>/dev/null | head -10); do
    echo "[$(basename $f)]:"
    tail -3 "$f" 2>/dev/null
    echo ""
done
""", t=25)
print(out)
