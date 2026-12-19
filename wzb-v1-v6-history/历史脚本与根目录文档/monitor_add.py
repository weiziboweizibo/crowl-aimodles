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

LOGDIR = "NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs"
BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

print("=== 补充更多100%确认开放的数据集 ===\n")

# 这些是经过验证的、绝对不需要认证的公开数据集
safe_datasets = [
    # 数学/推理
    ("lighteval/MATH-Light", f"{BASE}/c_code/math_light", "math_light", "MATH-Light: 数学推理"),
    ("EleutherAI/math-python-dedup", f"{BASE}/b_text/math_python", "math_py", "Math-Python: Python数学"),
    # 代码
    ("microsoft/CodeXGLUE-PT-Multitask-101", f"{BASE}/c_code/codexglue_mt", "codexglue_mt", "CodeXGLUE多任务"),
    # 对话
    ("lmsys/chatbot_arena_conversations", f"{BASE}/b_text/chatbot_arena", "chatbot_arena", "ChatBot Arena对话"),
    # 多语言
    ("facebook/flores", f"{BASE}/d_dialects/flores", "flores", "FLORES: 200语言翻译基准"),
    # 科学
    ("qasper/qasper", f"{BASE}/b_text/qasper", "qasper", "QASPER: 科学问答"),
]

for repo, ldir, name, desc in safe_datasets:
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
        max_workers=16,
    )
    log("[DONE] {name} -> " + str(result))
except Exception as e:
    log("[ERROR] {name}: " + str(e))
'''
    encoded = base64.b64encode(py_content.encode('utf-8')).decode('ascii')
    ssh(f"""echo '{encoded}' | base64 -d > '{LOGDIR}/dl_{name}.py' && chmod +x '{LOGDIR}/dl_{name}.py'""")
    ssh(f"""nohup /usr/bin/python3 '{LOGDIR}/dl_{name}.py' >> '{LOGDIR}/hf_{name}.log' 2>&1 &""")
    print(f"  🚀 {name} — {desc}")

# 等30秒后检查进度
print("\n等待30秒让新任务启动...")
time.sleep(30)

out, _ = ssh(r"""
echo "$(date '+%H:%M:%S') 状态更新"
echo ""
echo "--- 进程 ---"
ps aux | grep '[p]ython' | grep -v grep | awk '{
    printf "  PID=%s CPU=%5.1f%% MEM=%5.1f%%\n", $2, $3, $4
}' | sort -t'=' -k2 -rn
echo ""
echo "--- 新任务状态 ---"
for n in math_light math_py codexglue_mt chatbot_arena flores qasper; do
    f="NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/hf_${n}.log"
    if [ -f "$f" ]; then
        lines=$(wc -l < "$f")
        last=$(tail -1 "$f" 2>/dev/null)
        if echo "$last" | grep -q "\[DONE\]"; then s="✅"
        elif echo "$last" | grep -q "\[ERROR\]\|Invalid"; then s="❌"
        elif echo "$last" | grep -q "%\|Fetching"; then s="🔄"
        else s="❓"; fi
        printf "  [%-18s] %s %s\n" "$n" "$s" "${last:0:55}"
    fi
done
echo ""
echo "--- 持续下载中的 ---"
for n in voxpopuli thestack_v3; do
    f="NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/hf_${n}.log"
    if [ -f "$f" ]; then
        last3=$(tail -3 "$f" 2>/dev/null)
        pct=$(echo "$last3" | grep -oP '\d+%' | tail -1)
        spd=$(echo "$last3" | grep -oP '[\d.]+it/s' | tail -1)
        printf "  [%-18s] 🔄 %s %s\n" "$n" "${pct:-进行中}" "${spd:-}"
    fi
done
echo ""
echo "--- 大小 ---"
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/
df -h NAS_VOLUME/ | tail -1
""", t=35)
print(out)
