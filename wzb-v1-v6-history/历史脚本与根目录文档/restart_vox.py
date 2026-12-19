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

print("=== 重启 VoxPopuli + 补充数据集 ===\n")

# 1. 重启 VoxPopuli (resume_download会跳过已下载的文件)
datasets = [
    ("facebook/voxpopuli", f"{BASE}/d_dialects/voxpopuli", "voxpopuli_v4"),
    # 补充更多大体积开放数据集
    ("cais/mmlu", f"{BASE}/b_text/mmlu", "mmlu", "MMLU: 多任务语言理解57科目"),
    ("allenai/social_i_qa", f"{BASE}/b_text/social_iqa", "social_iqa", "Social-IQA: 社交推理"),
    ("quora/QQP", f"{BASE}/b_text/qqp", "qqp", "QQP: Quora问题对"),
    ("glue", f"{BASE}/b_text/glue", "glue", "GLUE: NLU基准"),
]

for repo, ldir, name in datasets[:1]:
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
    print(f"  🚀 {name} — 重启(将自动跳过已完成的159个文件)")

# 同时启动其他补充数据集
for repo, ldir, name, desc in datasets[1:]:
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

time.sleep(15)

# 验证
out, _ = ssh(r"""
echo "$(date '+%H:%M:%S')"
echo "--- 进程 ---"
ps aux | grep '[p]ython' | grep -v grep | awk '{
    printf "  CPU=%5s%% MEM=%5s%%\n", $3, $4
}'
echo ""
echo "--- VoxPopuli进度 ---"
f="NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/hf_voxpopuli_v4.log"
if [ -f "$f" ]; then
    lines=$(wc -l < "$f")
    last=$(tail -3 "$f" 2>/dev/null)
    echo "${lines}行:"
    echo "$last"
fi
echo ""
echo "--- 大小 ---"
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/
df -h NAS_VOLUME/ | tail -1
""", t=30)
print(out)
