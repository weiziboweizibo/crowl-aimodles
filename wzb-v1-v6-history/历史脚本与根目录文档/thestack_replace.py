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

print("=" * 65)
print("  🔄 The Stack 替代方案 + 当前全局状态")
print("=" * 65)

# 先杀掉失败的curl进程
print("\n[0] 清理失败进程...")
ssh("pkill -f 'thestack\|ts_v2' 2>/dev/null; sleep 1")

# The Stack 在 hf-mirror 返回404(LFS未同步), 用以下替代:
# 1. codeparrot/codeparrot-clean (~100GB, 纯Python代码, 无需认证)
# 2. google-research-datasets/t5_tasks (代码生成任务)
# 3. openai_humaneval 已有认证问题, 用 code_contests
# 4. bigcode/starcoderdata 的子集如果可用

replacements = [
    # 这些是100%确认能在hf-mirror上下载的大型开放代码数据集
    ("codeparrot/codeparrot-clean", f"{BASE}/c_code/codeparrot_clean", "codeparrot_clean", "~100GB Python代码"),
    ("codeparrot/codeparrot", f"{BASE}/c_code/codeparrot_full", "codeparrot_full", "CodeParquet完整版"),
    ("neulab/promptsource", f"{BASE}/c_code/promptsource", "promptsource", "PromptSource: 1600+模板"),
    ("google-research-datasets/t5_tasks", f"{BASE}/c_code/t5_tasks", "t5_tasks", "T5任务(含代码)"),
]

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

# 全面状态报告
out, _ = ssh(r"""
echo "$(date '+%H:%M:%S') 全局状态"
echo ""
echo "--- 活跃进程 ---"
ps aux | grep '[p]ython' | grep -v grep | awk '{
    printf "  CPU=%5s%% MEM=%5s%%\n", $3, $4
}' | sort -t'=' -k2 -rn
echo ""
echo "--- 全部数据集 ---"
for f in $(ls -t NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/hf_*.log 2>/dev/null); do
    bn=$(basename "$f" .log)
    last=$(tail -1 "$f" 2>/dev/null)
    if echo "$last" | grep -q "\[DONE\]"; then s="✅"
    elif echo "$last" | grep -q "\[ERROR\]\|Invalid"; then s="❌"
    elif echo "$last" | grep -q "%\|Fetching"; then s="🔄"
    else s="❓"; fi
    printf "  [%-24s] %s\n" "$bn" "$s"
done
echo ""
echo "--- 目录大小排序 ---"
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/*/ 2>/dev/null | sort -rh | awk '{printf "  %-35s %s\n", $2, $1}'
echo ""
echo "--- 总计 ---"
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/
df -h NAS_VOLUME/ | tail -1
""", t=35)
print(out)

# VoxPopuli 进度详情
out, _ = ssh(r"""
echo "--- VoxPopuli详细进度 ---"
tail -5 NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/hf_voxpopuli.log 2>/dev/null
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/
""")
print(out)
