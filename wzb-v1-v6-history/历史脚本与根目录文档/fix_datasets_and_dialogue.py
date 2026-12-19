import paramiko
import time
import base64

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

def r(cmd, timeout=60):
    try:
        i, o, e = ssh.exec_command(cmd, timeout=timeout)
        return o.read().decode('utf-8', errors='replace').strip()
    except Exception as ex:
        return f"ERR: {ex}"

BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw"
LOGDIR = f"{BASE}/../nas_download_scripts/logs"

print("=" * 70)
print("FIX: Install datasets + Download Dialogue Data")
print(time.strftime('%H:%M:%S'))
print("=" * 70)

# Step 1: Install datasets library
print("\n[1] 安装 datasets 库...")
install_out = r("pip3 install datasets 2>&1 | tail -5", timeout=180)
print(f"   {install_out[:200]}")

# Verify installation
verify = r("python3 -c 'import datasets; print(datasets.__version__)' 2>&1", timeout=30)
print(f"   datasets version: {verify}")

if "No module" in verify:
    print("   ❌ 安装失败，尝试pip方式...")
    alt_install = r("/usr/bin/python3 -m pip install datasets --user 2>&1 | tail -5", timeout=180)
    print(f"   {alt_install[:200]}")

# Step 2: Download dialogue data with working method
print("\n[2] 启动对话数据下载:")

def launch_ds(repo_id, local_dir, name):
    py = 'import os,time,sys\n'
    py += 'sys.path.insert(0,"/REDACTED_HOME/.local/lib/python3.11/site-packages")\n'
    py += 'os.environ["HF_ENDPOINT"]="https://hf-mirror.com"\n'
    py += f'lf="{LOGDIR}/ds_{name}.log"\n'
    py += 'def w(m):\n open(lf,"a").write(m+"\\n");print(m,flush=True)\n'
    py += f'w("[START-DS] {name} "+time.strftime("%H:%M:%S"))\n'
    py += 'try:\n from datasets import load_dataset\n'
    py += f' ds=load_dataset("{repo_id}",trust_remote_code=True)\n'
    py += f' ds.save_to_disk("{local_dir}")\n'
    py += f' w("[DONE-DS] {name}")\n'
    py += 'except Exception as ex:\n w("[ERROR-DS] "+str(ex))\n'
    enc = base64.b64encode(py.encode()).decode()
    r(f"mkdir -p '{LOGDIR}' '{local_dir}'")
    r(f"echo '{enc}'|base64 -d>{LOGDIR}/ds_{name}.py && chmod +x {LOGDIR}/ds_{name}.py")
    r(f">{LOGDIR}/ds_{name}.log")
    r(f"nohup /usr/bin/python3 {LOGDIR}/ds_{name}.py>>{LOGDIR}/ds_{name}.log 2>&1&")

dialogue_datasets = [
    ("HuggingFaceH4/no_robots", f"{BASE}/a_dialogue/ds_no_robots", "no_robots"),
    ("HuggingFaceH4/ultrachat_200k", f"{BASE}/a_dialogue/ds_ultrachat", "ultrachat"),
    ("lmsys/chatbot_arena_conversations", f"{BASE}/a_dialogue/ds_chatbot_arena", "chatbot_arena"),
    ("Open-Orca/OpenOrca", f"{BASE}/a_dialogue/ds_openorca", "openorca"),
]

for repo, ldir, name in dialogue_datasets:
    existing = r(f"du -sb '{ldir}' 2>/dev/null | cut -f1")
    if existing and int(existing) > 1048576:
        print(f"   SKIP {name}: exists")
        continue
    launch_ds(repo, ldir, name)
    print(f"   🚀 {name}")

# Step 3: Also try direct JSON downloads that should work
print("\n[3] 尝试直接JSON下载(备用方案):")

json_downloads = [
    # Alpaca from actual raw content URL
    ("alpaca_data",
     "https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json",
     f"{BASE}/a_dialogue/json_alpaca"),
    
    # ShareGPT format data
    ("vicuna_sharegpt",
     "https://huggingface.co/datasets/stingning/ultrachat/resolve/main/train.json?download=true",
     f"{BASE}/a_dialogue/json_ultrachat_raw"),
]

for name, url, ddir in json_downloads:
    existing = r(f"ls {ddir}/*.json 2>/dev/null | head -1")
    if existing:
        print(f"   SKIP {name}")
        continue
    pid = r(f"mkdir -p '{ddir}' && cd '{ddir}' && nohup wget --tries=50 --timeout=600 --continue "
           f"'{url}' -O '{name}.json' >>/tmp/wget_json.log 2>&1 & echo $!")
    if pid and pid.isdigit():
        print(f"   OK {name} [PID={pid}]")
    else:
        print(f"   FAIL {name}")

# Step 4: Check wget status
print("\n[4] Wget下载状态:")
time.sleep(5)

# Check successful downloads
out = r("""for dir in NAS_VOLUME/科研素材/v42_infinite_dataset/raw/a_music/dl_* NAS_VOLUME/科研素材/v42_infinite_dataset/raw/a_tts/dl_* NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/dl_* NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/dl_*; do
    if [ -d "$dir" ]; then
        total=$(find "$dir" -type f -exec stat -c%s {} + 2>/dev/null | awk '{s+=$1}END{print s+0}')
        if [ "$total" -gt 1048576 ]; then
            echo "${total}|$(basename $dir)"
        fi
    fi
done | sort -rn""", timeout=30)

if out:
    print("   已下载数据:")
    for line in out.split('\n')[:15]:
        if '|' in line:
            sz, nm = line.split('|', 1)
            sz_b = int(sz) if sz.isdigit() else 0
            if sz_b > 1073741824:
                ss = f"{sz_b/1073741824:.2f}GB"
            elif sz_b > 1048576:
                ss = f"{sz_b/1048576:.1f}MB"
            else:
                ss = f"{sz_b/1024:.0f}KB"
            print(f"      {ss:>8}  {nm}")

# Final process count
py_count = r("ps aux | grep python3 | grep -v grep | wc -l")
wget_count = r("ps aux | grep wget | grep -v grep | wc -l")
disk = r("df -h NAS_VOLUME/ | tail -1")

print(f"\n📊 进程: Python={py_count}, Wget={wget_count}")
print(f"💾 磁盘: {disk}")

ssh.close()
print("\n✅ Done!")
