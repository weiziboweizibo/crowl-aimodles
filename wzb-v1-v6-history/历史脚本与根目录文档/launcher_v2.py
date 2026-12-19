import paramiko
import time

NAS_IP = "REDACTED_NAS_HOST"
NAS_USER = "REDACTED_USER"
NAS_PASS = "REDACTED_PASSWORD"

def ssh(cmd, t=120):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(NAS_IP, username=NAS_USER, password=NAS_PASS, timeout=t)
    i, o, e = c.exec_command(cmd, timeout=t)
    out = o.read().decode('utf-8', errors='replace')
    err = e.read().decode('utf-8', errors='replace')
    c.close()
    return out, err

def sftp_write(remote_path, content):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(NAS_IP, username=NAS_USER, password=NAS_PASS, timeout=30)
    sftp = c.open_sftp()
    with sftp.open(remote_path, 'w') as f:
        f.write(content)
    sftp.close()
    c.close()

# 生成下载脚本内容
script_content = r'''#!/bin/bash
export PATH="/usr/bin:/bin:$HOME/.local/bin:$PATH"
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HUB_ENABLE_HF_TRANSFER=0
export PYTHONUNBUFFERED=1

RAW="NAS_VOLUME/科研素材/v42_infinite_dataset/raw"
LOGDIR="NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs"
mkdir -p "$LOGDIR"

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOGDIR/full_download.log"; }

log "=========================================="
log "  FULL DOWNLOAD v2.0 - ALL missing datasets"
log "=========================================="

pkill -f 'hf download' 2>/dev/null || true
pkill -f 'curl.*wiki.*bz2' 2>/dev/null || true
sleep 2

launch_hf() {
    local repo="$1" local_dir="$2" name="$3"
    mkdir -p "$local_dir"
    log "[LAUNCH] $name -> $local_dir (repo=$repo)"
    nohup bash -c '
export PATH="/usr/bin:/bin:$HOME/.local/bin:$PATH"
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HUB_ENABLE_HF_TRANSFER=0
export PYTHONUNBUFFERED=1
logfile="$LOGDIR/hf_'"$name"'.log"
echo "[START] '"$name"' ($(date +%H:%M:%S))" >> "$logfile"
/usr/bin/python3 << PYEOF
from huggingface_hub import snapshot_download
import os
os.environ["HF_ENDPOINT"]="https://hf-mirror.com"
try:
    snapshot_download(
        repo_id="'"$repo"'",
        repo_type="dataset",
        local_dir="'"$local_dir"'",
        local_dir_use_symlinks=False,
        resume_download=True,
        max_workers=8,
    )
    print("[DONE] '"$name"'")
except Exception as e:
    print(f"[ERROR] '"$name"': {e}")
PYEOF
echo "[EXIT] '"$name"' ($?) ($(date +%H:%M:%S))" >> "$logfile"
' &
    sleep 1
}

log "[1/5] TEXT datasets..."
launch_hf "HPLT/HPLT3.0"                    "$RAW/b_text/hplt_3.0"           "hplt30"
launch_hf "wikitext/wikitext-103-v1"         "$RAW/b_text/wikitext103"       "wikitext103"
launch_hf "deepmind/pg19"                    "$RAW/b_text/pg19"              "pg19"
launch_hf "arxiv/arxiv-dataset"              "$RAW/b_text/arxiv"             "arxiv"

log "[2/5] CODE datasets..."
launch_hf "bigcode/the-stack"                "$RAW/c_code/the_stack_v1"      "thestack"
launch_hf "HuggingFaceH4/CodeAlpaca_20K"     "$RAW/c_code/codealpaca"        "codealpaca"
launch_hf "openai/openai-humaneval"          "$RAW/c_code/humaneval"         "humaneval"
launch_hf "codeparrot/apps"                  "$RAW/c_code/apps"              "apps"
launch_hf "OpenCoder-LLM/RefineCode-code-corpus-meta" "$RAW/c_code/refinecode" "refinecode"

log "[3/5] TTS/AUDIO datasets..."
launch_hf "microsoft/hifi-gan"               "$RAW/a2_tts_parallel/hifi_tts"   "hifigan"

log "[3b] MUSAN via curl..."
mkdir -p "$RAW/a2_tts_parallel/musanDATA_ROOT"
nohup bash -c '
cd "'"$RAW/a2_tts_parallel/musan"'"
curl -L -o musan.tar.gz "https://openslr.org/resources/17/musan.tar.gz" \
    --connect-timeout 30 --max-time 3600 -C - 2>/dev/null && \
tar xzf musan.tar.gz 2>/dev/null && rm -f musan.tar.gz
echo "[DONE] musan ($(date +%H:%M:%S))" >> "'"$LOGDIR"'/musan.log"
' &

log "[4/5] DIALECT datasets..."
launch_hf "longmaodata/Cantonese-ASR"         "$RAW/d_dialects/cantonese_asr"  "cantonese_asr"
launch_hf "mozilla-foundation/common_voice_17_0" "$RAW/d_dialects/commonvoice" "commonvoice17"

log "[5/5] Wikipedia check + launch missing..."
download_wiki() {
    local lang="$1"
    local wf="$RAW/b_text/wiki_${lang}.xml.bz2"
    if [ -f "$wf" ] && [ "$(stat -c%s "$wf" 2>/dev/null || echo 0)" -gt 1048576 ]; then
        return 0
    fi
    log "[Wiki] Starting $lang..."
    (
        for attempt in 1 2 3 4 5; do
            CODE=$(curl -k -L -s -o "$wf" -w "%{http_code}" --max-time 600 \
                "https://dumps.wikimedia.org/${lang}wiki/latest/${lang}wiki-latest-pages-articles.xml.bz2" 2>/dev/null)
            SZ=$(stat -c%s "$wf" 2>/dev/null || echo 0)
            if [ "$CODE" = "200" ] && [ "$SZ" -gt 1048576 ]; then
                log "[Wiki] DONE $lang ($(($SZ/1048576))MB)"
                return 0
            fi
            log "[Wiki] RETRY $lang att=$attempt (HTTP=$CODE)"
            rm -f "$wf"
            sleep 30
        done
        log "[Wiki] FAIL $lang"
    ) &
}

for lang in de fr es ja ru pt it ar hi ko zh vi th id sv cs pl tr uk he fa bn te nl eu el hu ka ms sw ca no fi da ro bg hr sk lt sl sr lv et af; do
    download_wiki "$lang"
done
sleep 3

log ""
log "========== LAUNCH COMPLETE =========="
log "Jobs launched:"
ps aux | grep '[p]ython' | grep -v grep | wc -l | xargs -I{} echo "  python procs: {}"
ps aux | grep '[c]url' | grep -v grep | wc -l | xargs -I{} echo "  curl procs: {}"
du -sh "$RAW"/b_text "$RAW"/c_code "$RAW"/a2_tts_parallel "$RAW"/d_dialects 2>/dev/null | sort -rh
df -h NAS_VOLUME/ | tail -1
log "=========================================="
'''

print("上传脚本到NAS...")
REMOTE_SCRIPT = "/REDACTED_HOME/full_download_v2.sh"
sftp_write(REMOTE_SCRIPT, script_content)

print("执行脚本...")
out, err = ssh(f"chmod +x {REMOTE_SCRIPT} && bash {REMOTE_SCRIPT}", t=90)
print(out)
if err.strip():
    print("STDERR:", err[:500])

time.sleep(8)

print("\n验证进程状态:")
out, _ = ssh(r"""
echo "=== 活跃Python进程 ==="
ps aux | grep '[p]ython' | grep -v grep | head -15
echo ""
echo "=== 活跃curl进程 ==="
ps aux | grep '[c]url' | grep -v grep | head -10
echo ""
echo "=== 最新日志 ==="
tail -25 NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/full_download.log 2>/dev/null
echo ""
echo "=== 各数据集大小变化 ==="
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/*/ NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/*/ 2>/dev/null | sort -rh | head -20
""", t=30)
print(out)

print("\n" + "=" * 70)
