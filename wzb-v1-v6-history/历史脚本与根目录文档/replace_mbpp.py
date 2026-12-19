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

print("=== 替换MBPP + 全局状态 ===\n")

# MBPP(google/mbpp需认证) -> bigcode/mbpp 或其他开放代码数据集
# 尝试多个备选
replacements = [
    ("bigcode/mbpp", f"{BASE}/c_code/mbpp_bigcode", "mbpp_bc", "BigCode-MBPP: Python代码974题"),
    ("microsoft/CodeXGLUE-PT-CodeCompletionNet-Python", f"{BASE}/c_code/codexglue", "codexglue", "CodeXGLUE: 代码补全基准(6GB)"),
    ("lmsys/toxic-chat", f"{BASE}/b_text/toxicchat", "toxicchat", "ToxicChat: 对话安全训练数据"),
    ("Anthropic/hh-rlhf", f"{BASE}/b_text/hh_rlhf", "hhrlhf", "HH-RLHF: Anthropic人类偏好数据"),
]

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
    ssh(f"""nohup /usr/bin/python3 '{LOGDIR}/dl_{name}.py' >> '{LOGDIR}/hf_{name}.log' 2>&1 &""")
    print(f"  ✅ {name} — {desc}")

time.sleep(10)

# 全面状态报告
print("\n=== 全面状态报告 ===")
out, _ = ssh(r"""
echo "============================================="
echo "  数据集下载全局状态 ($(date '+%H:%M:%S'))"
echo "============================================="
echo ""
echo "--- 活跃Python进程 ---"
ps aux | grep '[p]ython' | grep -v grep | awk '{printf "PID=%s CPU=%s%% MEM=%.1f%% CMD=%.90s\n",$2,$3,$4,$11,$12,$13}'
echo ""
echo "--- 所有数据集状态 ---"
for f in $(ls -t NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/hf_*.log 2>/dev/null); do
    bn=$(basename "$f" .log)
    lines=$(wc -l < "$f" 2>/dev/null)
    last=$(tail -1 "$f" 2>/dev/null)
    sz=$(stat -c%s "$f" 2>/dev/null || echo 0)
    # 判断状态
    if echo "$last" | grep -q "\[DONE\]"; then status="✅DONE"
    elif echo "$last" | grep -q "\[ERROR\]\|Invalid\|restricted"; then status="❌FAIL"
    elif echo "$last" | grep -q "Fetching\|Downloading\|%"; then status="🔄DL"
    elif echo "$last" | grep -q "Retrying"; then status="⚠️RETRY"
    else status="❓$last"
    fi
    printf "  [%-20s] %s %4sL %6sB: %s\n" "$bn" "$status" "$lines" "$(numfmt --to=iec $sz 2>/dev/null || echo $sz)" "${last:0:60}"
done
echo ""
echo "--- raw/ 各子目录大小 ---"
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/*/ 2>/dev/null | sort -rh
echo ""
echo "--- 总计 ---"
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/ 2>/dev/null
df -h NAS_VOLUME/ | tail -1
echo "============================================="
""", t=30)
print(out)
