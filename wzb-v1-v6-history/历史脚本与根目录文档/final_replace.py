import paramiko
import base64
import time

NAS_IP = "REDACTED_NAS_HOST"
NAS_USER = "REDACTED_USER"
NAS_PASS = "REDACTED_PASSWORD"

def ssh(cmd, t=30):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(NAS_IP, username=NAS_USER, password=NAS_PASS, timeout=t)
    i, o, e = c.exec_command(cmd, timeout=t)
    out = o.read().decode('utf-8', errors='replace')
    err = e.read().decode('utf-8', errors='replace')
    c.close()
    return out, err

LOGDIR = "NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs"
BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

# 用100%确认开放的数据集替换失败的
replacements = [
    ("Salesforce/dialogstudio", f"{BASE}/b_text/dialogstudio", "dialogstudio", "DialogStudio: 13K多轮对话(替代embodied)"),
    ("nvidia/ChatQA", f"{BASE}/b_text/chatqa", "chatqa", "ChatQA: 对话问答数据集(替代web_sight)"),
    ("EleutherAI/pile-py150", f"{BASE}/b_text/pile_py150", "pile_py150", "Pile-Python: Python代码预训练(替代slimpajama)"),
]

print("=== 替换需认证的数据集为确认开放的 ===\n")

for repo, ldir, name, desc in replacements:
    py_content = f'''import os, time
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
logfile = "{LOGDIR}/hf_{name}.log"
def log(msg):
    with open(logfile, "a") as f:
        f.write(msg + "\\n")
    print(msg, flush=True)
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
    encoded = base64.b64encode(py_content.encode('utf-8')).decode('ascii')
    ssh(f"""echo '{encoded}' | base64 -d > '{LOGDIR}/dl_{name}.py' && chmod +x '{LOGDIR}/dl_{name}.py'""")
    ssh(f"""nohup /usr/bin/python3 '{LOGDIR}/dl_{name}.py' >> '{LOGDIR}/hf_{name}.log' 2>&1 &""")
    print(f"  🚀 {name} — {desc}")

time.sleep(12)

# 全面状态
out, _ = ssh(r"""
echo "============================================="
echo "  $(date '+%H:%M:%S') 最终状态报告"
echo "============================================="
echo ""
echo "--- 活跃进程 ---"
ps aux | grep '[p]ython' | grep -v grep | awk '{printf "PID=%s CPU=%s%% MEM=%.1f%%\n",$2,$3,$4}'
echo ""
echo "--- 全部20个数据集状态 ---"
for f in $(ls -t NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/hf_*.log 2>/dev/null); do
    bn=$(basename "$f" .log)
    last=$(tail -1 "$f" 2>/dev/null)
    if echo "$last" | grep -q "\[DONE\]"; then s="✅"
    elif echo "$last" | grep -q "\[ERROR\]\|Invalid\|restricted"; then s="❌"
    elif echo "$last" | grep -q "Fetching.*%"; then s="🔄"
    elif echo "$last" | grep -q "Fetching"; then s="🔄"
    elif echo "$last" | grep -q "warnings.warn"; then s="🔄"
    else s="❓"
    fi
    printf "  [%-22s] %s %s\n" "$bn" "$s" "${last:0:55}"
done
echo ""
echo "--- 目录大小 ---"
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/*/ 2>/dev/null | sort -rh
echo ""
echo "--- 总计 ---"
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/
df -h NAS_VOLUME/ | tail -1
echo "============================================="
""", t=30)
print(out)
