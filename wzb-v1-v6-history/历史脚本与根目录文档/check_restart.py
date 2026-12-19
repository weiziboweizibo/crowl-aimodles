import paramiko

NAS_IP = "REDACTED_NAS_HOST"
NAS_USER = "REDACTED_USER"
NAS_PASS = "REDACTED_PASSWORD"

def ssh(cmd, t=35):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(NAS_IP, username=NAS_USER, password=NAS_PASS, timeout=t)
    i, o, e = c.exec_command(cmd, timeout=t)
    out = o.read().decode('utf-8', errors='replace')
    err = e.read().decode('utf-8', errors='replace')
    c.close()
    return out, err

out, _ = ssh(r"""
echo "$(date '+%H:%M:%S') 详细状态"
echo ""
echo "--- 所有下载数据集最终状态 ---"
for f in $(ls -t NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/hf_*.log 2>/dev/null); do
    bn=$(basename "$f" .log)
    last=$(tail -1 "$f" 2>/dev/null)
    if echo "$last" | grep -q "\[DONE\]"; then s="✅DONE"
    elif echo "$last" | grep -q "\[ERROR\]"; then
        if echo "$last" | grep -q "closed connection"; then s="⚠️DISC"
        elif echo "$last" | grep -q "Invalid\|restricted"; then s="❌AUTH"
        else s="❌ERR"; fi
    elif echo "$last" | grep -q "%"; then
        pct=$(echo "$last" | grep -oP '\d+%' | tail -1)
        s="🔄${pct}"
    else s="❓"; fi
    printf "  %-24s %s\n" "$bn" "$s"
done

echo ""
echo "--- VoxPopuli v4日志最后5行 ---"
tail -5 NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/hf_voxpopuli_v4.log 2>/dev/null

echo ""
echo "--- 新增数据集状态 ---"
for n in mmlu social_iqa qqp glue; do
    f="NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/hf_${n}.log"
    if [ -f "$f" ]; then
        last=$(tail -1 "$f" 2>/dev/null)
        if echo "$last" | grep -q "\[DONE\]"; then echo "  $n ✅"
        elif echo "$last" | grep -q "\[ERROR\]"; then echo "  $n ❌ ${last:0:50}"
        else echo "  $n 🔄 ${last:0:55}"; fi
    else echo "  $n (无日志)"; fi
done

echo ""
echo "--- 总大小 ---"
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/
df -h NAS_VOLUME/ | tail -1

# 检查VoxPopuli目录实际有多少文件
echo ""
echo "--- VoxPopuli目录文件数 ---"
find NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/voxpopuli/ -type f 2>/dev/null | wc -x | xargs -I{} echo "  {}个文件"
""", t=35)
print(out)

print("\n=== 重启VoxPopuli完成剩余部分 ===")
# 再次重启VoxPopuli
import base64
LOGDIR = "NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs"
BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/voxpopuli"

py_content = f'''import os, time
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
logfile = "{LOGDIR}/hf_voxpopuli_v5.log"
def log(msg):
    with open(logfile, "a") as f:
        f.write(msg + "\\n")
    print(msg, flush=True)
log("[START] voxpopuli_v5 ({time.strftime('%H:%M:%S')})")
try:
    from huggingface_hub import snapshot_download
    result = snapshot_download(
        repo_id="facebook/voxpopuli",
        repo_type="dataset",
        local_dir="{BASE}",
        local_dir_use_symlinks=False,
        resume_download=True,
        max_workers=16,
    )
    log("[DONE] voxpopuli_v5 -> " + str(result))
except Exception as e:
    log("[ERROR] voxpopuli_v5: " + str(e))
'''
encoded = base64.b64encode(py_content.encode('utf-8')).decode('ascii')
ssh(f"""echo '{encoded}' | base64 -d > '{LOGDIR}/dl_voxpopuli_v5.py' && chmod +x '{LOGDIR}/dl_voxpopuli_v5.py'""")
ssh(f"""nohup /usr/bin/python3 '{LOGDIR}/dl_voxpopuli_v5.py' >> '{LOGDIR}/hf_voxpopuli_v5.log' 2>&1 &""")
print("  🚀 voxpopuli_v5 已启动 (第5次重试)")

import time; time.sleep(12)

out2, _ = ssh(r"""
echo "--- 进程 ---"
ps aux | grep '[p]ython' | grep -v grep | awk '{
    printf "  CPU=%5s%% MEM=%5s%%\n", $3, $4
}'
echo ""
echo "--- v5进度 ---"
tail -3 NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/hf_voxpopuli_v5.log 2>/dev/null
""", t=20)
print(out2)
