import paramiko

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

print("=== 安装 huggingface_hub ===\n")

# 1. 找pip
out, _ = ssh("which pip pip3 2>/dev/null; ls /usr/bin/pip* /usr/local/bin/pip* 2>/dev/null; python3 -m pip --version 2>&1")
print(f"[1] pip位置:\n{out}")

# 2. 用python3 -m pip安装
print("\n[2] 安装 huggingface_hub[cli]...")
out, _ = ssh("/usr/bin/python3 -m pip install 'huggingface_hub[cli]' 2>&1 | tail -10", t=180)
print(out)

# 3. 验证安装
print("\n[3] 验证:")
out, _ = ssh("/usr/bin/python3 -m hf --version 2>&1; /usr/bin/python3 -c 'from huggingface_hub import snapshot_download; print(\"OK\")' 2>&1")
print(out)

# 4. 现在重新启动下载
print("\n[4] 重新启动全部下载...")
script = r'''#!/bin/bash
export PATH="/usr/bin:/bin:$HOME/.local/bin:$PATH"
export HF_ENDPOINT="https://hf-mirror.com"
export PYTHONUNBUFFERED=1

RAW="NAS_VOLUME/科研素材/v42_infinite_dataset/raw"
LOGDIR="NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs"
mkdir -p "$LOGDIR"

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOGDIR/dl_v4.log"; }

log "=========================================="
log "  DOWNLOAD v4.0 (with hf CLI installed)"
log "=========================================="

pkill -f 'python.*hf\|python.*huggingface' 2>/dev/null || true
sleep 1

launch() {
    local repo="$1" local_dir="$2" name="$3"
    mkdir -p "$local_dir"
    log "[LAUNCH] $name ($repo)"
    nohup /usr/bin/python3 -m hf download "$repo" --repo-type dataset --local-dir "$local_dir" \
        >> "$LOGDIR/hf_${name}.log" 2>&1 &
    sleep 1
}

log "[1/4] TEXT datasets..."
launch "HPLT/HPLT3.0"              "$RAW/b_text/hplt_3.0"      "hplt30"
launch "wikitext/wikitext-103-v1"   "$RAW/b_text/wikitext103"   "wikitext103"
launch "deepmind/pg19"             "$RAW/b_text/pg19"          "pg19"

log "[2/4] CODE datasets..."
launch "bigcode/the-stack"         "$RAW/c_code/the_stack_v1"  "thestack"
launch "HuggingFaceH4/CodeAlpaca_20K" "$RAW/c_code/codealpaca"  "codealpaca"
launch "openai/openai-humaneval"    "$RAW/c_code/humaneval"     "humaneval"
launch "codeparrot/apps"            "$RAW/c_code/apps"          "apps"
launch "OpenCoder-LLM/RefineCode-code-corpus-meta" "$RAW/c_code/refinecode" "refinecode"

log "[3/4] DIALECT datasets..."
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

sleep 3
log ""
log "=== DONE LAUNCHING ==="
sleep 2
ps aux | grep '[p]ython.*hf' | grep -v grep | wc -l | xargs -I{} echo "  HF procs: {}"
du -sh "$RAW"/b_text "$RAW"/c_code "$RAW"/d_dialects 2>/dev/null | sort -rh
df -h NAS_VOLUME/ | tail -1
'''

import base64
encoded = base64.b64encode(script.encode('utf-8')).decode('ascii')

out, _ = ssh(f"""echo '{encoded}' | base64 -d > /REDACTED_HOME/dlv4.sh && chmod +x /REDACTED_HOME/dlv4.sh && bash /REDACTED_HOME/dlv4.sh""", t=90)
print(out)

# 等待并验证
import time; time.sleep(12)

print("\n=== 验证进程 ===")
out, _ = ssh(r"""
echo "--- 日志 ---"
tail -25 NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/dl_v4.log 2>/dev/null
echo ""
echo "--- Python/HF进程 ---"
ps aux | grep '[p]ython' | grep -v grep | head -15
echo ""
echo "--- 各数据集日志最后3行 ---"
for f in $(ls -t NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/hf_*.log 2>/dev/null | head -12); do
    bn=$(basename "$f")
    echo "[$bn]: $(tail -1 '$f' 2>/dev/null)"
done
""", t=30)
print(out)
