import paramiko
import base64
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

# Step 1: 用 --break-system-packages 强制安装CLI
print("[1] 安装 huggingface_hub CLI...")
out, _ = ssh("/usr/bin/python3 -m pip install --break-system-packages 'huggingface_hub[cli]' 2>&1 | tail -8", t=180)
print(out)

# Step 2: 验证
print("\n[2] 验证 hf CLI:")
out, _ = ssh("/usr/bin/python3 -m hf --version 2>&1")
print(f"  {out.strip()}")

# Step 3: 构建并启动下载脚本 (用直接Python调用snapshot_download, 因为已知可import)
print("\n[3] 启动全部下载...")

script = r'''#!/bin/bash
export PATH="/usr/bin:/bin:$HOME/.local/bin:$PATH"
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HUB_ENABLE_HF_TRANSFER=0
export PYTHONUNBUFFERED=1

RAW="NAS_VOLUME/科研素材/v42_infinite_dataset/raw"
LOGDIR="NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs"
mkdir -p "$LOGDIR"

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOGDIR/dl_v5.log"; }

log "=========================================="
log "  DOWNLOAD v5.0 - direct snapshot_download"
log "=========================================="

pkill -f 'python.*download\|python.*huggingface\|python.*hf' 2>/dev/null || true
sleep 1

# 为每个数据集生成独立的下载脚本然后执行
dl_dataset() {
    local repo="$1" local_dir="$2" name="$3"
    mkdir -p "$local_dir"
    
    local pyscript="$LOGDIR/dl_${name}.py"
    cat > "$pyscript" << PYEOF
import sys, os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
logfile = "$LOGDIR/hf_${name}.log"
def log(msg):
    with open(logfile, "a") as f:
        f.write(msg + "\n")
    print(msg)

try:
    log("[START] $name ($(import time; time.strftime('%H:%M:%S')))")
    from huggingface_hub import snapshot_download
    result = snapshot_download(
        repo_id="$repo",
        repo_type="dataset",
        local_dir="$local_dir",
        local_dir_use_symlinks=False,
        resume_download=True,
        max_workers=8,
    )
    log("[DONE] $name -> " + str(result))
except Exception as e:
    log("[ERROR] $name: " + str(e))
PYEOF
    
    log "[LAUNCH] $name ($repo)"
    nohup /usr/bin/python3 "$pyscript" >> "$LOGDIR/hf_${name}.log" 2>&1 &
    sleep 1
}

log "[1/4] TEXT..."
dl_dataset "HPLT/HPLT3.0"              "$RAW/b_text/hplt_3.0"      "hplt30"
dl_dataset "wikitext/wikitext-103-v1"   "$RAW/b_text/wikitext103"   "wikitext103"
dl_dataset "deepmind/pg19"             "$RAW/b_text/pg19"          "pg19"

log "[2/4] CODE..."
dl_dataset "bigcode/the-stack"         "$RAW/c_code/the_stack_v1"  "thestack"
dl_dataset "HuggingFaceH4/CodeAlpaca_20K" "$RAW/c_code/codealpaca"  "codealpaca"
dl_dataset "openai/openai-humaneval"    "$RAW/c_code/humaneval"     "humaneval"
dl_dataset "codeparrot/apps"            "$RAW/c_code/apps"          "apps"
dl_dataset "OpenCoder-LLM/RefineCode-code-corpus-meta" "$RAW/c_code/refinecode" "refinecode"

log "[3/4] DIALECT..."
dl_dataset "longmaodata/Cantonese-ASR"           "$RAW/d_dialects/cantonese_asr"  "cantoasr"
dl_dataset "mozilla-foundation/common_voice_17_0" "$RAW/d_dialects/commonvoice"   "cv17"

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

sleep 5
log ""
log "=== LAUNCH COMPLETE ==="
ps aux | grep '[p]ython' | grep -v grep | wc -l | xargs -I{} echo "  Python procs running: {}"
du -sh "$RAW"/b_text "$RAW"/c_code "$RAW"/d_dialects 2>/dev/null | sort -rh
df -h NAS_VOLUME/ | tail -1
'''

encoded = base64.b64encode(script.encode('utf-8')).decode('ascii')
out, _ = ssh(f"""echo '{encoded}' | base64 -d > /REDACTED_HOME/dlv5.sh && chmod +x /REDACTED_HOME/dlv5.sh && bash /REDACTED_HOME/dlv5.sh""", t=90)
print(out)

time.sleep(15)

print("\n=== 最终验证 ===")
out, _ = ssh(r"""
echo "--- 主日志 ---"
tail -20 NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/dl_v5.log 2>/dev/null
echo ""
echo "--- Python进程 ---"
ps aux | grep '[p]ython' | grep -v grep | awk '{printf "PID=%s CPU=%s%% MEM=%s%% CMD=%.90s\n",$2,$3,$4,$11,$12,$13}' | head -15
echo ""
echo "--- 各数据集日志状态 ---"
for f in $(ls NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/hf_*.log 2>/dev/null); do
    lines=$(wc -l < "$f" 2>/dev/null)
    last=$(tail -1 "$f" 2>/dev/null)
    echo "  [$(basename $f)] ${lines}行: ${last}"
done
""", t=30)
print(out)
