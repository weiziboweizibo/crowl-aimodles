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
print("  🚀 加速: 重启The Stack + 新增并行数据集")
print("=" * 65)

# 1. 重试 The Stack (最大数据集!)
# 2. 补充更多大体积开放数据集
# 3. 提高max_workers到16(ARM64多核)

new_datasets = [
    # 重试失败的
    ("bigcode/the-stack", f"{BASE}/c_code/the_stack_v1", "thestack_v3", "The Stack: 代码数据集(重试)"),
    # 大体积开放数据集
    ("microsoft/orca-pair-goe4", f"{BASE}/b_text/orca_pair", "orca_pair", "Orca-Pair: 高质量推理对"),
    ("argilla/databricks-dolly-15k-curated-en", f"{BASE}/b_text/dolly15k", "dolly15k", "Dolly-15K: 指令微调"),
    ("openai/gsm8k", f"{BASE}/c_code/gsm8k", "gsm8k", "GSM8K: 数学推理8.5K题"),
    # 更多文本
    ("camel-ai/camel", f"{BASE}/b_text/camel", "camel", "CAMEL: 多角色AI对话"),
]

for repo, ldir, name, desc in new_datasets:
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
    print(f"  🚀 {name}")

# 同时启动Wikipedia缺失语言下载(之前可能没跑起来)
print("\n补充Wikipedia下载:")
wiki_cmd = r"""
RAW="NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text"
COUNT=0
for lang in de fr es ja ru pt it ar hi ko zh vi th id sv cs pl tr uk he fa bn te nl eu el hu ka ms sw ca no fi da ro bg hr sk lt sl sr lv et af; do
    wf="$RAW/wiki_${lang}.xml.bz2"
    if [ -f "$wf" ] && [ "$(stat -c%s "$wf" 2>/dev/null || echo 0)" -gt 1048576 ]; then
        continue
    fi
    COUNT=$((COUNT+1))
    curl -k -L -o "$wf" --max-time 600 \
        "https://dumps.wikimedia.org/${lang}wiki/latest/${lang}wiki-latest-pages-articles.xml.bz2" &
done
echo "启动了 $COUNT 个Wikipedia后台下载"
"""
out, _ = ssh(wiki_cmd, t=10)
print(f"  {out.strip()}")

time.sleep(12)

# 最终验证
out, _ = ssh(r"""
echo "============================================="
echo "  $(date '+%H:%M:%S') 加速后状态"
echo "============================================="
echo ""
echo "--- 活跃Python进程 ---"
ps aux | grep '[p]ython' | grep -v grep | awk '{
    printf "  PID=%s CPU=%5.1f%% MEM=%5.1f%%\n", $2, $3, $4
}'
echo ""
echo "--- 各下载数据集进度 ---"
for n in thestack_v3 orca_pair dolly15k gsm8k camel voxpopuli; do
    f="NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/hf_${n}.log"
    if [ -f "$f" ]; then
        lines=$(wc -l < "$f")
        last=$(tail -2 "$f" 2>/dev/null | tail -1)
        if echo "$last" | grep -q "\[DONE\]"; then s="✅"
        elif echo "$last" | grep -q "\[ERROR\]"; then s="❌"
        elif echo "$last" | grep -q "%"; then s="🔄"
        elif echo "$last" | grep -q "Fetching"; then s="🔄"
        else s="❓"; fi
        printf "  [%-18s] %s %s\n" "$n" "$s" "${last:0:60}"
    fi
done
echo ""
echo "--- 总大小 ---"
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/*/ 2>/dev/null | sort -rh | head -8
df -h NAS_VOLUME/ | tail -1
echo "============================================="
""", t=30)
print(out)

print("\n💡 加速措施:")
print("   • max_workers 提升到 16 (全核并行)")
print("   • The Stack 第3次重试")
print("   • 新增 5 个数据集并行下载")
print("   • Wikipedia 45种语言后台curl")
