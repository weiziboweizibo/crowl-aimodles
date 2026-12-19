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

print("=" * 65)
print("  🗑️ 删除 raw/raw/ + 📥 重下载4个数据集")
print("=" * 65)

# ===== Step 1: 删除 raw/raw/ =====
print("\n[1] 删除 raw/raw/ (39GB重复数据)...")
out, _ = ssh(r"""
echo "删除前:"
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/raw/
rm -rf NAS_VOLUME/科研素材/v42_infinite_dataset/raw/raw/
RC=$?
echo ""
if [ $RC -eq 0 ]; then echo "✅ raw/raw/ 已删除 (RC=$RC)"
else echo "❌ 删除失败 RC=$RC"; fi
echo ""
echo "删除后:"
ls -la NAS_VOLUME/科研素材/v42_infinite_dataset/raw/raw/ 2>&1 | head -3
echo ""
df -h NAS_VOLUME/ | tail -1
""", t=60)
print(out)

# ===== Step 2: 先检查PG-19的data/子目录 =====
print("\n[2] 检查 PG-19 data/ 子目录...")
out, _ = ssh(r"""
ls -laR NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/pg19DATA_ROOT/ 2>/dev/null | head -20
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/pg19DATA_ROOT/ 2>/dev/null
find NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/pg19DATA_ROOT/ -type f 2>/dev/null | head -10
""", t=15)
print(out)
has_pg_data = 'data/' in out and ('.txt' in out or '.json' in out or '.gz' in out or '.jsonl' in out)

# ===== Step 3: 启动4个数据集下载 =====
datasets_to_dl = [
    ("EleutherAI/pile", f"{BASE}/b_text/pile", "pile_v2", "PILE: ~800GB 超大规模文本"),
    ("togethercomputer/RedPajama-Data-1T", f"{BASE}/b_text/redpajama", "redpajama_v2", "RedPajama: ~1T tokens"),
    ("mozilla-foundation/common_voice_17_0", f"{BASE}/d_dialects/commonvoice", "cv17_v2", "CommonVoice17: 多语言语音"),
]

# PG-19: 如果data/有内容就只补下，没有就全下
if has_pg_data:
    print("  PG-19 data/ 有内容，检查完整性后决定...")
else:
    datasets_to_dl.append(("deepmind/pg19", f"{BASE}/b_text/pg19", "pg19_v2", "PG-19: ~40GB 英文书籍"))

print(f"\n[3] 启动 {len(datasets_to_dl)} 个数据集下载...")

for repo, ldir, name, desc in datasets_to_dl:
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

time.sleep(12)

# 验证
print("\n[4] 验证:")
out, _ = ssh(r"""
echo "--- 进程 ---"
ps aux | grep '[p]ython' | grep -v grep | awk '{
    printf "  CPU=%5s%% MEM=%5s%%\n", $3, $4
}'
echo ""
echo "--- 新任务日志 ---"
for n in pile_v2 redpajama_v2 cv17_v2; do
    f="NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/hf_${n}.log"
    if [ -f "$f" ]; then
        lines=$(wc -l < "$f")
        last=$(tail -2 "$f" 2>/dev/null | tail -1)
        printf "  [%-18s] %s\n" "$n" "${last:0:70}"
    fi
done
echo ""
echo "--- 磁盘 ---"
df -h NAS_VOLUME/ | tail -1
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/
""", t=30)
print(out)
