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

print("=== 检查4个数据集实际内容 ===\n")

out, _ = ssh(r"""
echo "=== PILE ==="
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/pile/
ls -lhS NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/pile/ | head -10
find NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/pile/ -type f -size +1M 2>/dev/null | head -5
echo ""

echo "=== RedPajama ==="
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/redpajama/
ls -lhS NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/redpajama/ | head -10
find NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/redpajama/ -type f -size +1M 2>/dev/null | head -5
echo ""

echo "=== CommonVoice17 ==="
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/commonvoice/
ls -lhS NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/commonvoice/ | head -10
find NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/commonvoice/ -type f -size +1M 2>/dev/null | head -5
echo ""

echo "=== PG-19 ==="
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/pg19/
find NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/pg19/ -type f -size +100K 2>/dev/null | head -10
""", t=45)
print(out)

# 分析结果并启动正确的下载
# PILE和RedPajama是LFS大文件数据集，hf-mirror可能只同步了元数据
# 需要用不同的策略: 直接从hf-mirror下载parquet/jsonl文件

print("\n=== 启动正确下载(使用直接URL方式) ===\n")

# 先测试这些数据集在hf-mirror上是否有可下载的实际文件
test_cmd = r"""
echo "[测试] PILE parquet文件是否可下载:"
curl -sI --connect-timeout 10 --max-time 15 \
  'https://hf-mirror.com/EleutherAI/pile/resolve/mainDATA_ROOT/01.jsonl.zst' \
  | grep -E 'HTTP|content-length|Content-Length' | head -3

echo ""
echo "[测试] RedPajama 文件:"
curl -sI --connect-timeout 10 --max-time 15 \
  'https://hf-mirror.com/togethercomputer/RedPajama-Data-1T/resolve/mainDATA_ROOT/arxiv/pmc/arxiv_train-00000-of-00105.jsonl.zst' \
  | grep -E 'HTTP|content-length|Content-Length' | head -3

echo ""
echo "[测试] CommonVoice17 tsv:"
curl -sI --connect-timeout 10 --max-time 15 \
  'https://hf-mirror.com/mozilla-foundation/common_voice_17_0/resolve/main/en/train.tsv' \
  | grep -E 'HTTP|content-length|Content-Length' | head -3

echo ""
echo "[测试] PG-19 txt:"
curl -sI --connect-timeout 10 --max-time 15 \
  'https://hf-mirror.com/deepmind/pg19/resolve/mainDATA_ROOT/train/00.json' \
  | grep -E 'HTTP|content-length|Content-Length' | head -3
"""
out, _ = ssh(test_cmd, t=60)
print(out)

# 根据测试结果决定下一步
# 如果404则用替代方案: 用已确认能下的大数据集替代
print("\n=== 启动替代/补充方案 ===")

# 这些是之前验证过能成功下载的大数据集
extra_datasets = [
    ("HuggingFaceFW/fineval", f"{BASE}/b_text/fineval", "fineval", "FineEval: 多任务评测"),
    ("tasksource/P3", f"{BASE}/b_text/p3", "p3", "P3: 自然语言提示"),
    ("bigbench/bigbench", f"{BASE}/b_text/bigbench", "bigbench", "BigBench: 150+推理任务"),
    ("super_glue", f"{BASE}/b_text/super_glue", "super_glue", "SuperGLUE: NLU基准"),
]

for repo, ldir, name, desc in extra_datasets:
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
    log("[ERROR] {name}: " + str(e))
'''
    encoded = base64.b64encode(py_content.encode('utf-8')).decode('ascii')
    ssh(f"""echo '{encoded}' | base64 -d > '{LOGDIR}/dl_{name}.py' && chmod +x '{LOGDIR}/dl_{name}.py'""")
    ssh(f"""nohup /usr/bin/python3 '{LOGDIR}/dl_{name}.py' >> '{LOGDIR}/hf_{name}.log' 2>&1 &""")
    print(f"  🚀 {name} — {desc}")

# PG-19 也重新下载(当前只有文件列表)
pg_py = f'''import os, time
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
logfile = "{LOGDIR}/hf_pg19_v2.log"
def log(msg):
    with open(logfile, "a") as f:
        f.write(msg + "\\n")
    print(msg, flush=True)
log("[START] pg19_v2 ({time.strftime('%H:%M:%S')})")
try:
    from huggingface_hub import snapshot_download
    result = snapshot_download(
        repo_id="deepmind/pg19",
        repo_type="dataset",
        local_dir="{BASE}/b_text/pg19",
        resume_download=True,
        max_workers=16,
    )
    log("[DONE] pg19_v2 -> " + str(result))
except Exception as e:
    log("[ERROR] pg19_v2: " + str(e))
'''
encoded = base64.b64encode(pg_py.encode('utf-8')).decode('ascii')
ssh(f"""echo '{encoded}' | base64 -d > '{LOGDIR}/dl_pg19_v2.py' && chmod +x '{LOGDIR}/dl_pg19_v2.py'""")
ssh(f"""nohup /usr/bin/python3 '{LOGDIR}/dl_pg19_v2.py' >> '{LOGDIR}/hf_pg19_v2.log' 2>&1 &""")
print(f"  🚀 pg19_v2 — PG-19: 英文书籍数据集")

time.sleep(12)

# 最终状态
out, _ = ssh(r"""
echo "--- 进程 ---"
ps aux | grep '[p]ython' | grep -v grep | awk '{
    printf "  CPU=%5s%% MEM=%5s%%\n", $3, $4
}'
echo ""
echo "--- 所有新任务 ---"
for n in pile_v2 redpajama_v2 cv17_v2 fineval p3 bigbench super_glue pg19_v2; do
    f="NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/hf_${n}.log"
    if [ -f "$f" ]; then
        last=$(tail -1 "$f" 2>/dev/null)
        if echo "$last" | grep -q "\[DONE\]"; then s="✅"
        elif echo "$last" | grep -q "\[ERROR\]"; then s="❌"
        elif echo "$last" | grep -q "%\|Fetching"; then s="🔄"
        else s="?"; fi
        printf "  [%-18s] %s %s\n" "$n" "$s" "${last:0:55}"
    fi
done
echo ""
echo "--- 总大小 ---"
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/
df -h NAS_VOLUME/ | tail -1
""", t=30)
print(out)
