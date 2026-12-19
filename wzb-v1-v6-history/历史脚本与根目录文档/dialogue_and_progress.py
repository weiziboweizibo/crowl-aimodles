import paramiko
import time
import base64

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

def r(cmd, timeout=30):
    try:
        i, o, e = ssh.exec_command(cmd, timeout=timeout)
        return o.read().decode('utf-8', errors='replace').strip()
    except Exception as ex:
        return f"ERR: {ex}"

BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw"
LOGDIR = f"{BASE}/../nas_download_scripts/logs"

print("=" * 70)
print("DIALOGUE DATA + PROGRESS CHECK -", time.strftime('%H:%M:%S'))
print("=" * 70)

# ============================================================
# DIALOGUE DATA via datasets.load_dataset() (bypasses LFS issue)
# ============================================================
print("\n[1] 使用datasets库下载对话数据:")

dialogue_datasets = [
    # These work via streaming API even if snapshot fails
    ("HuggingFaceH4/no_robots", f"{BASE}/a_dialogue/ds_no_robots", "no_robots"),
    ("HuggingFaceH4/ultrachat_200k", f"{BASE}/a_dialogue/ds_ultrachat", "ultrachat"),
    ("lmsys/chatbot_arena_conversations", f"{BASE}/a_dialogue/ds_chatbot_arena", "chatbot_arena"),
    ("Open-Orca/OpenOrca", f"{BASE}/a_dialogue/ds_openorca", "openorca"),
]

def launch_ds(repo_id, local_dir, name):
    """Use datasets.load_dataset() + save_to_disk() instead of snapshot"""
    py = 'import os,time\n'
    py += 'os.environ["HF_ENDPOINT"]="https://hf-mirror.com"\n'
    py += 'lf="' + LOGDIR + f'/ds_{name}.log"\n'
    py += 'def w(m):\n open(lf,"a").write(m+"\\n");print(m,flush=True)\n'
    py += f'w("[START-DS] {name} "+time.strftime("%H:%M:%S"))\n'
    py += 'try:\n'
    py += ' from datasets import load_dataset\n'
    py += f' ds=load_dataset("{repo_id}",trust_remote_code=True)\n'
    py += f' ds.save_to_disk("{local_dir}")\n'
    py += f' w("[DONE-DS] {name}")\n'
    py += 'except Exception as ex:\n w("[ERROR-DS] {name}: "+str(ex))\n'
    enc = base64.b64encode(py.encode()).decode()
    r(f"mkdir -p '{LOGDIR}' '{local_dir}'")
    r(f"echo '{enc}'|base64 -d>{LOGDIR}/ds_{name}.py && chmod +x {LOGDIR}/ds_{name}.py")
    r(f">{LOGDIR}/ds_{name}.log")
    r(f"nohup /usr/bin/python3 {LOGDIR}/ds_{name}.py>>{LOGDIR}/ds_{name}.log 2>&1&")

for repo, ldir, name in dialogue_datasets:
    existing = r(f"du -sb '{ldir}' 2>/dev/null | cut -f1")
    if existing and int(existing) > 1048576:
        print(f"   SKIP {name}: exists")
        continue
    try:
        launch_ds(repo, ldir, name)
        print(f"   OK {name}")
    except Exception as e:
        print(f"   FAIL {name}: {e}")

# Also try some text-based instruction datasets that might work
print("\n[2] 尝试更多对话数据集:")
more_dialogue = [
    ("mosaicml/instruct-vision", f"{BASE}/a_dialogue/ds_instruct_vision", "instruct_vision"),
    ("glaiveai/glaive-function-calling-v2", f"{BASE}/a_dialogue/ds_glaive_fc", "glaive_fc"),
]

for repo, ldir, name in more_dialogue:
    existing = r(f"du -sb '{ldir}' 2>/dev/null | cut -f1")
    if existing and int(existing) > 1048576:
        print(f"   SKIP {name}: exists")
        continue
    try:
        launch_ds(repo, ldir, name)
        print(f"   OK {name}")
    except Exception as e:
        print(f"   FAIL {name}: {e}")

# ============================================================
# CURRENT DOWNLOAD PROGRESS
# ============================================================
print("\n[3] 当前下载进度:")
time.sleep(5)

# Count processes
py_procs = r("ps aux | grep python3 | grep -v grep | wc -l")
wget_procs = r("ps aux | grep wget | grep -v grep | wc -l")
print(f"   Python进程: {py_procs}")
print(f"   Wget进程: {wget_procs}")

# Check growing files (downloads in progress)
print("\n   正在下载的文件(>5MB):")
out = r("""find NAS_VOLUME/科研素材/v42_infinite_dataset/raw/ -type f \\( -name '*.tar.gz' -o -name '*.zip' -o -name '*.bz2' -o -name '*.parquet' \\) -size +5M 2>/dev/null | while read f; do
    size=$(stat -c%s "$f" 2>/dev/null)
    fname=$(basename "$f")
    parent=$(dirname "$f" | xargs basename)
    echo "${size} ${parent}/${fname}"
done | sort -rn | head -25""", timeout=30)

if out:
    for line in out.split('\n')[:20]:
        if line.strip():
            parts = line.split(None, 1)
            if len(parts) == 2:
                size_bytes = int(parts[0])
                if size_bytes > 1073741824:
                    size_str = f"{size_bytes/1073741824:.2f} GB"
                elif size_bytes > 1048576:
                    size_str = f"{size_bytes/1048576:.1f} MB"
                else:
                    size_str = f"{size_bytes/1024:.0f} KB"
                print(f"      {size_str}  {parts[1]}")

# Phase summary
print("\n[4] 各阶段数据汇总:")
phases = {
    'a_music': 'A-Music',
    'a_tts': 'A-TTS',
    'c_code': 'C-Code',
    'd_dialects': 'D-Dialects',
    'a_dialogue': 'A-Dialogue',
    'a_augment': 'A-Augment',
    'b_text': 'B-Text',
}

total_size = 0
for dir_name, label in phases.items():
    out, err = r(f"du -sb {BASE}/{dir_name} 2>/dev/null | cut -f1", timeout=15)
    if out and out.isdigit():
        size_gb = int(out) / 1073741824
        total_size += int(out)
        print(f"   {label}: {size_gb:.1f} GB")
    else:
        print(f"   {label}: (计算中...)")

disk = r("df -h NAS_VOLUME/ | tail -1")
print(f"\n💾 磁盘: {disk}")
print(f"📊 已下载数据总计: {total_size/1073741824:.1f} GB ({total_size/1099511627776:.2f} TB)")

# Network speed
s1 = r("cat /proc/net/dev | head -3 | tail -1")
time.sleep(3)
s2 = r("cat /proc/net/dev | head -3 | tail -1")
try:
    p1,p2=s1.split(),s2.split()
    if len(p1)>=10 and len(p2)>=10:
        sp=(int(p2[1])-int(p1[1]))//3
        if sp>1048576:
            print(f"🌐 ⬇️ {sp/1048576:.1f} MB/s")
        elif sp>1024:
            print(f"🌐 ⬇️ {sp/1024:.1f} KB/s")
except:
    pass

ssh.close()
print("\n✅ Done!")
