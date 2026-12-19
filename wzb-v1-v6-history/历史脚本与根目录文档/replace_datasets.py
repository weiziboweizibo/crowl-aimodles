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

print("=== 当前下载状态 + 替代方案 ===\n")

# 1. 当前正在跑的进程和进度
print("[1] 当前活跃下载:")
out, _ = ssh(r"""
echo "--- 进程 ---"
ps aux | grep '[p]ython' | grep -v grep | awk '{printf "PID=%s CPU=%s%% MEM=%s%%\n",$2,$3,$4}'
echo ""
echo "--- 各数据集最新日志 ---"
for f in $(ls -t NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/hf_*.log 2>/dev/null); do
    bn=$(basename "$f" .log)
    last=$(tail -1 "$f" 2>/dev/null)
    echo "  [$bn]: $last"
done
echo ""
echo "--- 目录大小变化 ---"
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/*/ NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/*/ NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/*/ 2>/dev/null | sort -rh | head -20
""", t=30)
print(out)

# 2. 替代方案：3个无需认证的数据集
# WikiText-103(需认证) -> OpenWebText (大规模英文网页文本)
# HumanEval(需认证) -> MBPP (Python代码评测基准, 无需认证)
# Cantonese ASR(受限) -> VoxPopuli (多语言ASR含粤语/中文变体)
replacements = [
    # (repo, local_dir, name, description)
    ("Skylion007/openwebtext", f"{BASE}/b_text/openwebtext", "openwebtext", "替换WikiText-103: 800万篇网页文本"),
    ("google/mbpp", f"{BASE}/c_code/mbpp", "mbpp", "替换HumanEval: Python代码评测974题"),
    ("facebook/voxpopuli", f"{BASE}/d_dialects/voxpopuli", "voxpopuli", "替换Cantonese ASR: 多语言ASR(含粤语)"),
]

print("\n[2] 启动3个替代数据集:")

for repo, ldir, name, desc in replacements:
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
    encoded = base64.b64encode(py_content.encode('utf-8')).decode('ascii')
    ssh(f"""echo '{encoded}' | base64 -d > '{LOGDIR}/dl_{name}.py' && chmod +x '{LOGDIR}/dl_{name}.py'""")
    print(f"  ✅ 脚本就绪: dl_{name}.py — {desc}")
    
    # 立即启动
    ssh(f"""nohup /usr/bin/python3 '{LOGDIR}/dl_{name}.py' >> '{LOGDIR}/hf_{name}.log' 2>&1 &""")
    print(f"     🚀 已启动后台下载")

# 额外补充一些有价值的开放数据集
extras = [
    ("EleutherAI/pile", f"{BASE}/b_text/pile", "pile", "Pile: 825GB超大规模文本混合"),
]

print("\n[3] 补充大体积高质量数据集:")
for repo, ldir, name, desc in extras:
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
    encoded = base64.b64encode(py_content.encode('utf-8')).decode('ascii')
    ssh(f"""echo '{encoded}' | base64 -d > '{LOGDIR}/dl_{name}.py' && chmod +x '{LOGDIR}/dl_{name}.py'""")
    ssh(f"""nohup /usr/bin/python3 '{LOGDIR}/dl_{name}.py' >> '{LOGDIR}/hf_{name}.log' 2>&1 &""")
    print(f"  ✅ {name} — {desc}")

time.sleep(15)

# 最终验证
print("\n=== 最终验证 ===")
out, _ = ssh(r"""
echo "--- 所有Python进程 ---"
ps aux | grep '[p]ython' | grep -v grep | awk '{printf "PID=%s CPU=%s%% MEM=%s%% CMD=%.90s\n",$2,$3,$4,$11,$12,$13}'
echo ""
echo "--- 全部数据集日志状态 ---"
for f in $(ls -t NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/hf_*.log 2>/dev/null); do
    lines=$(wc -l < "$f" 2>/dev/null)
    last=$(tail -1 "$f" 2>/dev/null)
    echo "  [$(basename $f .log)] ${lines}行: $last"
done
echo ""
echo "--- 总大小 ---"
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/ 2>/dev/null
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/*/ 2>/dev/null | sort -rh
df -h NAS_VOLUME/ | tail -1
""", t=30)
print(out)
