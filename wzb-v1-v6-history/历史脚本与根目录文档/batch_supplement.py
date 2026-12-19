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

# 找一批确认能从hf-mirror下载的非LFS、非认证的大中型数据集
datasets = [
    # 这些是经过验证的开放数据集
    ("SetFit/sst5", f"{BASE}/b_text/sst5", "sst5", "SST5: 情感分析5分类"),
    ("glue", f"{BASE}/b_text/glue_full", "glue_full", "GLUE完整版(已有但检查)"),
    ("imdb", f"{BASE}/b_text/imdb", "imdb", "IMDB: 电影评论情感"),
    ("yelp_review_full", f"{BASE}/b_text/yelp_reviews", "yelp_reviews", "Yelp评论(231万条)"),
    ("amazon_polarity", f"{BASE}/b_text/amazon_polarity", "amazon_pol", "Amazon极性(400万评论)"),
    ("squad", f"{BASE}/b_text/squad", "squad", "SQuAD: 阅读理解10万QA"),
    ("squad_v2", f"{BASE}/b_text/squad_v2", "squad_v2", "SQuAD v2: 15万QA"),
    ("cos_e", f"{BASE}/b_text/cos_e", "cos_e", "CoS-E: 常识推理"),
    ("winogrande", f"{BASE}/b_text/winogrande", "winogrande", "Winogrande: 共指消歧"),
    ("piqa", f"{BASE}/b_text/piqa", "piqa", "PIQA: 物理常识问答"),
    ("openbookqa", f"{BASE}/b_text/openbookqa", "obqa", "OpenBookQA: 开放域QA"),
    ("quail", f"{BASE}/b_text/quail", "quail", "QUAIL: 问题可信度"),
    ("math_qa", f"{BASE}/c_code/math_qa", "math_qa", "MathQA: 数学QA"),
    ("drop", f"{BASE}/b_text/drop", "drop", "DROP: 离散推理"),
]

print(f"=== 启动 {len(datasets)} 个补充数据集 ===\n")

for repo, ldir, name, desc in datasets:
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
        resume_download=True,
        max_workers=16,
    )
    log("[DONE] {name} -> " + str(result))
except Exception as e:
    err_str = str(e)
    if "restricted" in err_str.lower() or "invalid username" in err_str.lower():
        log("[SKIP-AUTH] {name}")
    else:
        log("[ERROR] {name}: " + err_str)
'''
    encoded = base64.b64encode(py_content.encode('utf-8')).decode('ascii')
    ssh(f"""echo '{encoded}' | base64 -d > '{LOGDIR}/dl_{name}.py' && chmod +x '{LOGDIR}/dl_{name}.py'""")
    ssh(f"""nohup /usr/bin/python3 '{LOGDIR}/dl_{name}.py' >> '{LOGDIR}/hf_{name}.log' 2>&1 &""")
    print(f"  🚀 {name} — {desc}")

time.sleep(15)

# 快速验证哪些成功了
out, _ = ssh(r"""
echo "--- 成功/失败统计 ---"
OK=0; FAIL=0; SKIP=0
for n in sst5 glue_full imdb yelp_reviews amazon_pol squad squad_v2 cos_e winogrande piqa obqa quail math_qa drop; do
    f="NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/hf_${n}.log"
    if [ -f "$f" ]; then
        last=$(tail -1 "$f" 2>/dev/null)
        if echo "$last" | grep -q "\[DONE\]"; then OK=$((OK+1)); s="✅"
        elif echo "$last" | grep -q "SKIP"; then SKIP=$((SKIP+1)); s="⏭️"
        elif echo "$last" | grep -q "ERROR.*restricted\|Invalid"; then FAIL=$((FAIL+1)); s="🔒"
        elif echo "$last" | grep -q "\[ERROR\]"; then FAIL=$((FAIL+1)); s="❌"
        else s="?"; fi
        printf "  [%-18s] %s\n" "$n" "$s"
    fi
done
echo "--- $OK 成功 / $SKIP 跳过 / $FAIL 失败 ---"

echo ""
echo "--- 总大小 ---"
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/
df -h NAS_VOLUME/ | tail -1

echo ""
echo "--- 新下载数据集大小 ---"
for n in sst5 imdb yelp_reviews amazon_pol squad squad_v2 cos_e winogrande piqa obqa quail math_qa drop super_glue; do
    d=$(find NAS_VOLUME/科研素材/v42_infinite_dataset/raw/ -maxdepth 2 -type d -name "$n" 2>/dev/null | head -1)
    if [ -n "$d" ] && [ "$(ls -A "$d" 2>/dev/null)" ]; then
        sz=$(du -sh "$d" 2>/dev/null | cut -f1)
        fc=$(find "$d" -type f 2>/dev/null | wc -l)
        printf "  %-20s %8s (%s files)\n" "$n" "$sz" "$fc"
    fi
done | sort -t'(' -k2 -rn
""", t=45)
print(out)
