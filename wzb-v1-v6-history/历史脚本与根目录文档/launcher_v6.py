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

# 数据集列表
datasets = [
    ("HPLT/HPLT3.0", "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/hplt_3.0", "hplt30"),
    ("wikitext/wikitext-103-v1", "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/wikitext103", "wikitext103"),
    ("deepmind/pg19", "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/pg19", "pg19"),
    ("bigcode/the-stack", "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/the_stack_v1", "thestack"),
    ("HuggingFaceH4/CodeAlpaca_20K", "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/codealpaca", "codealpaca"),
    ("openai/openai-humaneval", "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/humaneval", "humaneval"),
    ("codeparrot/apps", "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/apps", "apps"),
    ("OpenCoder-LLM/RefineCode-code-corpus-meta", "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/refinecode", "refinecode"),
    ("longmaodata/Cantonese-ASR", "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/cantonese_asr", "cantoasr"),
    ("mozilla-foundation/common_voice_17_0", "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/commonvoice", "cv17"),
]

LOGDIR = "NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs"

print(f"=== v6: 为{len(datasets)}个数据集生成独立下载脚本 ===\n")

# 为每个数据集生成独立的Python脚本内容
for repo, ldir, name in datasets:
    py_content = f'''import os, time
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
logfile = "{LOGDIR}/hf_{name}.log"

def log(msg):
    with open(logfile, "a") as f:
        f.write(msg + "\\n")
    print(msg)

log("[START] {name} ({time.strftime('%H:%M:%S')})")
try:
    from huggingface_hub import snapshot_download
    result = snapshot_download(
        repo_id="{repo}",
        repo_type="dataset",
        local_dir="{ldir}",
        local_dir_use_symlinks=False,
        resume_download=True,
        max_workers=8,
    )
    log("[DONE] {name} -> " + str(result))
except Exception as e:
    log("[ERROR] {name}: " + str(e))
'''
    # base64编码并通过SSH写入
    encoded = base64.b64encode(py_content.encode('utf-8')).decode('ascii')
    remote_path = f"{LOGDIR}/dl_{name}.py"
    ssh(f"""echo '{encoded}' | base64 -d > '{remote_path}' && chmod +x '{remote_path}'""")
    print(f"  ✅ 写入 dl_{name}.py ({len(py_content)} bytes)")

# 现在写启动脚本并执行
launch_script = f'''#!/bin/bash
export HF_ENDPOINT="https://hf-mirror.com"
export PYTHONUNBUFFERED=1
LOGDIR="{LOGDIR}"
log() {{ echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOGDIR/dl_v6.log"; }}

log "=== DOWNLOAD v6.0 - {len(datasets)} datasets ==="
pkill -f 'python.*dl_' 2>/dev/null; sleep 1

'''

for repo, ldir, name in datasets:
    launch_script += f'''log "[LAUNCH] {name}"\nnohup /usr/bin/python3 "{LOGDIR}/dl_{name}.py" >> "{LOGDIR}/hf_{name}.log" 2>&1 &\nsleep 1\n'''

launch_script += r'''
log "[WIKI] Starting Wikipedia..."
for lang in de fr es ja ru pt it ar hi ko zh vi th id sv cs pl tr uk he fa bn te nl eu el hu ka ms sw ca no fi da ro bg hr sk lt sl sr lv et af; do
    wf="NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/wiki_${lang}.xml.bz2"
    [ -f "$wf" ] && [ "$(stat -c%s "$wf" 2>/dev/null || echo 0)" -gt 1048576 ] && continue
    log "[Wiki] $lang"
    (curl -k -L -o "$wf" --max-time 600 "https://dumps.wikimedia.org/${lang}wiki/latest/${lang}wiki-latest-pages-articles.xml.bz2" && log "[Wiki] OK $lang") &
done

sleep 5
log "=== LAUNCH DONE ==="
ps aux | grep '[p]ython.*dl_' | grep -v grep | wc -l | xargs -I{{}} echo "  Running: {{}} procs"
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects 2>/dev/null | sort -rh
df -h NAS_VOLUME/ | tail -1
'''

encoded_launch = base64.b64encode(launch_script.encode('utf-8')).decode('ascii')
print("\n上传启动脚本...")
ssh(f"""echo '{encoded_launch}' | base64 -d > /REDACTED_HOME/dlv6.sh && chmod +x /REDACTED_HOME/dlv6.sh""")

print("执行...")
try:
    out, _ = ssh("bash /REDACTED_HOME/dlv6.sh", t=60)
    print(out)
except:
    print("(超时-正常)")

time.sleep(12)

print("\n=== 验证 ===")
out, _ = ssh(r"""
echo "--- 主日志 ---"
tail -15 NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/dl_v6.log 2>/dev/null
echo ""
echo "--- Python进程 ---"
ps aux | grep '[p]ython' | grep -v grep | awk '{printf "PID=%s CPU=%s%% CMD=%.80s\n",$2,$3,$11,$12,$13}' | head -15
echo ""
echo "--- 各数据集日志 ---"
for f in $(ls -t NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/hf_*.log 2>/dev/null | head -12); do
    lines=$(wc -l < "$f" 2>/dev/null)
    last=$(tail -1 "$f" 2>/dev/null)
    sz=$(stat -c%s "$f" 2>/dev/null || echo 0)
    echo "  [$(basename $f)] ${lines}行 ${sz}B: ${last}"
done
echo ""
echo "--- .py文件大小 ---"
ls -la NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/dl_*.py 2>/dev/null | head -12
""", t=30)
print(out)
