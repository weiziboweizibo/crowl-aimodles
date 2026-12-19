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

LOGDIR = "NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs"
BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

print("=== 重启失败项 + 补充更多开放数据集 ===\n")

# 1. 重试 The Stack (最大数据集) 和 VoxPopuli
# 加上更多大体积开放数据集来填满剩余空间
retry_list = [
    ("bigcode/the-stack", f"{BASE}/c_code/the_stack_v1", "thestack_v2", "The Stack v1 重试(代码~几百GB)"),
    ("facebook/voxpopuli", f"{BASE}/d_dialects/voxpopuli_v2", "voxpopuli_v2", "VoxPopuli 重试(多语言ASR)"),
    # 补充更多高质量大体积数据集
    ("stingning/embodied", f"{BASE}/b_text/embodied", "embodied", "Embodied: 多模态推理指令数据"),
    ("allenai/tulu-v2-sft-mixture", f"{BASE}/b_text/tulu_v2", "tulu_v2", "TULU-v2: 高质量指令微调混合"),
    ("HuggingFaceM4/web_sight", f"{BASE}/b_text/web_sight", "web_sight", "WebSight: 网页视觉推理100亿tokens"),
]

for repo, ldir, name, desc in retry_list:
    py_content = f'''import os, sys, time, signal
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
    log("[INFO] Starting snapshot_download for {repo}...")
    result = snapshot_download(
        repo_id="{repo}",
        repo_type="dataset",
        local_dir="{ldir}",
        local_dir_use_symlinks=False,
        resume_download=True,
        max_workers=8,
        timeout=60,
    )
    log("[DONE] {name} -> " + str(result))
except Exception as e:
    err_str = str(e)
    if "timed out" in err_str.lower() or "110" in err_str or "closed" in err_str.lower():
        log(f"[RETRY-WAIT] Connection issue, will auto-retry by resume...")
        # 尝试一次重连
        import time as t
        t.sleep(10)
        try:
            result = snapshot_download(
                repo_id="{repo}",
                repo_type="dataset",
                local_dir="{ldir}",
                local_dir_use_symlinks=False,
                resume_download=True,
                max_workers=4,
                timeout=120,
            )
            log("[DONE-RETRY] {name} -> " + str(result))
        except Exception as e2:
            log("[ERROR-RETRY] {name}: " + str(e2))
    else:
        log("[ERROR] {name}: " + str(e))
'''
    encoded = base64.b64encode(py_content.encode('utf-8')).decode('ascii')
    ssh(f"""echo '{encoded}' | base64 -d > '{LOGDIR}/dl_{name}.py' && chmod +x '{LOGDIR}/dl_{name}.py'""")
    ssh(f"""nohup /usr/bin/python3 '{LOGDIR}/dl_{name}.py' >> '{LOGDIR}/hf_{name}.log' 2>&1 &""")
    print(f"  🚀 {name} — {desc}")

# 也启动一些额外的超大文本数据集
extras = [
    ("cerebras/SlimPajama-627B", f"{BASE}/b_text/slimpajama", "slimpajama", "SlimPajama: 1.3T tokens 开放预训练"),
    ("togethercomputer/RedPajama-Data-1T", f"{BASE}/b_text/redpajama", "redpajama", "RedPajama: 1T tokens 超大规模"),
]

print("\n补充超大规模预训练数据集:")
for repo, ldir, name, desc in extras:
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
        timeout=60,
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

# 验证
out, _ = ssh(r"""
echo "--- 活跃进程 ---"
ps aux | grep '[p]ython' | grep -v grep | awk '{printf "PID=%s CPU=%s%% MEM=%s%% CMD=%.80s\n",$2,$3,$4,$11,$12,$13}'
echo ""
echo "--- 新任务日志 ---"
for n in thestack_v2 voxpopuli_v2 embodied tulu_v2 web_sight slimpajama redpajama; do
    f="NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/hf_${n}.log"
    if [ -f "$f" ]; then
        lines=$(wc -l < "$f")
        last=$(tail -1 "$f" 2>/dev/null)
        echo "[$n] ${lines}行: $last"
    fi
done
echo ""
echo "--- 总大小 ---"
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/ 2>/dev/null
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/*/ 2>/dev/null | sort -rh | head -10
""", t=30)
print(out)
