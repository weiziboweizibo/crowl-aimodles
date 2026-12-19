import paramiko
import time

NAS_IP = "REDACTED_NAS_HOST"
NAS_USER = "REDACTED_USER"
NAS_PASS = "REDACTED_PASSWORD"
BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw"
LOGS = "NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs"

def ssh(cmd, t=120):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(NAS_IP, username=NAS_USER, password=NAS_PASS, timeout=t)
    i, o, e = c.exec_command(cmd, timeout=t)
    out = o.read().decode('utf-8', errors='replace')
    err = e.read().decode('utf-8', errors='replace')
    c.close()
    return out, err

# 构建完整的并行下载脚本
download_script = r'''#!/bin/bash
export PATH="/usr/bin:/bin:$HOME/.local/bin:$PATH"
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HUB_ENABLE_HF_TRANSFER=0
export PYTHONUNBUFFERED=1

RAW="''' + BASE + '''"
LOGDIR="''' + LOGS + '''"
mkdir -p "$LOGDIR"

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOGDIR/full_download.log"; }

log "=========================================="
log "  FULL DOWNLOAD LAUNCHER v2.0"
log "  Target: Download ALL missing datasets (~0.4TB)"
log "=========================================="

kill_old() {
    pkill -f 'hf download' 2>/dev/null || true
    pkill -f 'curl.*wiki.*bz2' 2>/dev/null || true
    sleep 2
}

launch_hf() {
    local repo="$1" local_dir="$2" name="$3"
    mkdir -p "$local_dir"
    log "[LAUNCH] HF: $name -> $local_dir"
    nohup bash -c '
        export PATH="/usr/bin:/bin:$HOME/.local/bin:$PATH"
        export HF_ENDPOINT="https://hf-mirror.com"
        export HF_HUB_ENABLE_HF_TRANSFER=0
        export PYTHONUNBUFFERED=1
        echo "[START] ''' + """${name}""" + r''' ($(date +%H:%M:%S))" >> "''' + "$LOGDIR" + """/hf_${name}.log"
        /usr/bin/python3 -m pip install -q huggingface_hub 2>/dev/null
        python3 -c "
from huggingface_hub import snapshot_download
import os
os.environ[\"HF_ENDPOINT\"]=\"https://hf-mirror.com\"
try:
    snapshot_download(
        repo_id=\"""" + "'" + "${repo}" + "'" + """\",
        repo_type=\"dataset\",
        local_dir=\"""" + "'" + "${local_dir}" + "'" + """\",
        local_dir_use_symlinks=False,
        resume_download=True,
        max_workers=8,
    )
    print(\"[DONE] ''' + """${name}""" + r""'\")
except Exception as e:
    print(f\"[ERROR] ''' + """${name}""" + r''': {e}\")
" >> "''' + "$LOGDIR" + """/hf_${name}.log" 2>&1
        echo "[EXIT] ''' + """${name}""" + r''' ($?) ($(date +%H:%M:%S))" >> "''' + "$LOGDIR" + """/hf_${name}.log"
    ' &
    sleep 1
}

# ============================================================
# STEP 0: 清理旧进程
# ============================================================
log "[0] Cleaning old processes..."
kill_old

# ============================================================
# STEP 1: 大型文本数据集 (b_text/)
# ============================================================
log "[1] Launching TEXT datasets..."

launch_hf "HPLT/HPLT3.0"                    "$RAW/b_text/hplt_3.0"           "hplt30"
launch_hf "wikitext/wikitext-103-v1"         "$RAW/b_text/wikitext103"       "wikitext103"
launch_hf "deepmind/pg19"                    "$RAW/b_text/pg19"              "pg19"
launch_hf "arxiv/arxiv-dataset"              "$RAW/b_text/arxiv"             "arxiv"

# ============================================================
# STEP 2: 大型代码数据集 (c_code/)  
# ============================================================
log "[2] Launching CODE datasets..."

launch_hf "bigcode/the-stack"                "$RAW/c_code/the_stack_v1"      "thestack"
launch_hf "HuggingFaceH4/CodeAlpaca_20K"     "$RAW/c_code/codealpaca"        "codealpaca"
launch_hf "openai/openai-humaneval"          "$RAW/c_code/humaneval"         "humaneval"
launch_hf "codeparrot/apps"                  "$RAW/c_code/apps"              "apps"
launch_hf "OpenCoder-LLM/RefineCode-code-corpus-meta" "$RAW/c_code/refinecode" "refinecode"

# ============================================================
# STEP 3: TTS/音频数据集 (a2_tts_parallel/)
# ============================================================
log "[3] Launching TTS/AUDIO datasets..."

launch_hf "microsoft/hifi-gan"               "$RAW/a2_tts_parallel/hifi_tts"   "hifigan"

# musan via OpenSLR (curl)
log "[3b] MUSAN via OpenSLR..."
mkdir -p "$RAW/a2_tts_parallel/musanDATA_ROOT"
nohup bash -c '
    cd "'"$RAW/a2_tts_parallel/musan"'"
    curl -L -o musan.tar.gz "https://openslr.org/resources/17/musan.tar.gz" \
        --connect-timeout 30 --max-time 3600 -C - 2>/dev/null && \
    tar xzf musan.tar.gz 2>/dev/null && rm -f musan.tar.gz
    echo "[DONE] musan ($(date +%H:%M:%S))" >> "''' + "$LOGDIR" + """/musan.log"
' &

# ============================================================
# STEP 4: 方言数据集 (d_dialects/)
# ============================================================
log "[4] Launching DIALECT datasets..."

launch_hf "longmaodata/Cantonese-ASR"         "$RAW/d_dialects/cantonese_asr"  "cantonese_asr"

# CommonVoice 17.0
launch_hf "mozilla-foundation/common_voice_17_0" "$RAW/d_dialects/commonvoice" "commonvoice17"

# ============================================================
# STEP 5: 补充Wikipedia缺失语言
# ============================================================
log "[5] Checking Wikipedia completeness..."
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
                log "[Wiki] DONE $lang ($(numfmt --to=iec $SZ 2>/dev/null || echo ${SZ}B))"
                return 0
            fi
            log "[Wiki] RETRY $lang attempt=$attempt (HTTP=$CODE SZ=$SZ)"
            rm -f "$wf"
            sleep 30
        done
        log "[Wiki] FAIL $lang after 5 attempts"
    ) &
}

# 检查哪些大wiki缺失
for lang in de fr es ja ru pt it ar hi ko zh vi th id sv cs pl tr uk he fa bn te nl eu el hu ka ms sw ca no fi da ro bg hr sk lt sl sr lv et af; do
    download_wiki "$lang"
done
sleep 2

# ============================================================
# 汇总状态
# ============================================================
sleep 5
log ""
log "========== LAUNCH COMPLETE =========="
log "Active background jobs:"
jobs -l | head -20
log ""
log "HF download processes:"
ps aux | grep '[p]ython.*huggingface\|[h]f download' | wc -l | xargs -I{} echo "  {} processes running"
log ""
du -sh "$RAW"/b_text "$RAW"/c_code "$RAW"/a2_tts_parallel "$RAW"/d_dialects 2>/dev/null | sort -rh
df -h NAS_VOLUME/ | tail -1
log "=========================================="
'''

print("上传并执行全面下载脚本...")
out, err = ssh(download_script, t=60)
print(out)
if err.strip():
    print("STDERR:", err[:500])

# 等待启动完成
time.sleep(10)

# 验证进程是否在跑
print("\n验证下载进程:")
out, _ = ssh(r"""
echo "=== Python/HF进程 ==="
ps aux | grep -E 'python|huggingface|hf' | grep -v grep | awk '{printf "PID=%s CPU=%s%% MEM=%s%% CMD=%.100s\n",$2,$3,$4,$11,$12,$13}'
echo ""
echo "=== curl/wiki进程 ==="
ps aux | grep curl | grep -v grep | awk '{printf "PID=%s CPU=%s%% CMD=%.100s\n",$2,$3,$11,$12}'
echo ""
echo "=== 后台任务 ==="
jobs 2>/dev/null || true
echo ""
echo "=== 网络活动 ==="
ss -tnp | grep ESTAB | wc -x 2>/dev/null || ss -tnp | grep ESTAB | wc -l
echo ""
echo "=== 日志最新 ==="
tail -20 NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/full_download.log 2>/dev/null
""", t=20)
print(out)

print("\n" + "=" * 70)
print("  ✅ 全面下载已启动! 监控命令:")
print(f"  SSH到NAS后: tail -f {LOGS}/full_download.log")
print("=" * 70)
