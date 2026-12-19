import paramiko
import time

NAS = "REDACTED_NAS_HOST"
USER = "REDACTED_USER"
PASS = "REDACTED_PASSWORD"
BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(NAS, username=USER, password=PASS, timeout=15)

def r(cmd, t=30):
    try:
        i, o, e = ssh.exec_command(cmd, timeout=t)
        return o.read().decode('utf-8', errors='replace').strip()
    except Exception as ex:
        return f"ERR:{ex}"

print("=" * 70)
print("🌐 多源下载 — 从GitHub/原始来源直接获取数据")
print(f"时间: {time.strftime('%H:%M:%S')}")
print("=" * 70)

# ===== 策略: 用wget/curl直接从GitHub releases和学术源下载 =====
downloads = [
    # ===== A3 音乐 — 直接从GitHub/原始源 =====
    {
        "name": "ESC-50",
        "url": "https://github.com/karolpiczak/ESC-50/archive/master.zip",
        "dir": f"{BASE}/a_music/esc50_github",
        "method": "wget",
    },
    {
        "name": "GTZAN-genres",
        "url": "https://github.com/mdeff/fma/archive/master.zip",
        "dir": f"{BASE}/a_music/fma_github",
        "method": "wget",
    },
    {
        "name": "UrbanSound8K",
        "url": "https://github.com/karoldvl/UrbanSound8K/archive/master.zip",
        "dir": f"{BASE}/a_music/urbansound8k_github",
        "method": "wget",
    },
    {
        "name": "AudioMNIST",
        "url": "https://github.com/AndreasGouloudis/AudioMNIST/archive/main.zip",
        "dir": f"{BASE}/a_music/audiomnist_github",
        "method": "wget",
    },
    {
        "name": "RAVDESS",
        "url": "https://github.com/emmanouelas/RAVDESS-Speech-Emotion-Recognition/archive/refs/heads/master.zip",
        "dir": f"{BASE}/a_music/ravdess_github",
        "method": "wget",
    },

    # ===== A2/TTS 音频增强 — GitHub源 =====
    {
        "name": "LJSpeech",
        "url": "https:/DATA_ROOT.keithito.com/LJSpeech-1.1.tar.bz2",
        "dir": f"{BASE}/a2_tts_parallel/ljspeech_raw",
        "method": "wget",
    },
    {
        "name": "VCTK-Corpus",
        "url": "https://datashare.ed.ac.uk/bitstream/handle/10283/32135/VCTK-Corpus-0.92.zip",
        "dir": f"{BASE}/a2_tts_parallel/vctk_raw",
        "method": "wget",
    },
    {
        "name": "CMU-ARCTIC",
        "url": "https://www.data.johnzhang.co/cmu_arctic/cmu_us_arctic-0.95-release.tar.bz2",
        "dir": f"{BASE}/a2_tts_parallel/cmu_arctic_raw",
        "method": "wget",
    },
    {
        "name": "MUSAN-noise",
        "url": "https://www.openslr.org/resources/17/musan.tar.gz",
        "dir": f"{BASE}/a2_tts_parallel/musan_raw",
        "method": "wget",
    },

    # ===== C 代码 — GitHub公开代码数据集 =====
    {
        "name": "CodeParrot-data",
        "url": "https://huggingface.co/loubnabnl/codeparrot-clean/resolve/mainDATA_ROOT/train.parquet",
        "dir": f"{BASE}/c_code/codeparrot_direct",
        "method": "wget",
    },
    {
        "name": "CodeXGLUE",
        "url": "https://huggingface.co/microsoft/CodeXGLUE/resolve/main/TextClassification/Data/code_search_net/train.json",
        "dir": f"{BASE}/c_code/codexglue_direct",
        "method": "wget",
    },

    # ===== D 方言 — 开源语音数据 =====
    {
        "name": "AISHELL-3",
        "url": "https://www.openslr.org/resources/38/data_aishell3.tar.gz",
        "dir": f"{BASE}/d_dialects/aishell3_raw",
        "method": "wget",
    },
    {
        "name": "CommonVoice-corpus-13",
        "url": "https://voice-prod-datasets-external.s3.amazonaws.com/common-voice/cv-corpus-13.0-2023-03-09.tar.gz",
        "dir": f"{BASE}/d_dialects/cv13_raw",
        "method": "wget",
    },
]

print(f"计划下载 {len(downloads)} 个数据集\n")

ok_count = 0
for item in downloads:
    name = item["name"]
    url = item["url"]
    ddir = item["dir"]
    
    r(f"mkdir -p '{ddir}'")
    
    if item["method"] == "wget":
        # 用wget下载，后台运行，超时30分钟
        cmd = f"cd '{ddir}' && nohup wget --timeout=1800 --tries=3 -q --show-progress '{url}' -O '{name}.download' >> /tmp/dl_{name}.log 2>&1 & echo $!"
    else:
        cmd = f"echo 'unknown method'"
    
    pid = r(cmd)
    print(f"  {'✅' if pid and pid.isdigit() else '❌'} {name:25s} → {ddir.split('/')[-1]} (PID={pid})")
    if pid and pid.isdigit():
        ok_count += 1
    time.sleep(0.5)

# 同时尝试用HF的datasets库(非snapshot_download)来加载一些可能可用的
print("\n--- 尝试datasets库方式 ---")
hf_alt_datasets = [
    ("google/fleurs", f"{BASE}/d_dialects/fleurs_hf_ds", "fleurs_ds"),
    ("mozilla-foundation/common_voice_11_0", f"{BASE}/d_dialects/cv11_hf_ds", "cv11_ds"),
    ("ameslukk/corpus_of_chinese_text", f"{BASE}/b_text/cctext_ds", "cctext"),
    ("liyucheng/blog_zh", f"{BASE}/b_text/blogzh_ds", "blogzh_ds"),
    ("IDEA-FinNLP/Chinese-LLM-Alpaca-2", f"{BASE}/b_text/cnalpaca_ds", "cnalpaca"),
]

for repo, ldir, name in hf_alt_datasets:
    py = (
        'import os\n'
        'os.environ["HF_ENDPOINT"]="https://hf-mirror.com"\n'
        'os.environ["HF_HUB_ENABLE_HF_TRANSFER"]="0"\n'
        'try:\n'
        '  from datasets import load_dataset\n'
        f'  ds=load_dataset("{repo}",split="train",trust_remote_code=True)\n'
        f'  ds.save_to_disk("{ldir}")\n'
        f'  print("OK:"+str(len(ds)))\n'
        'except Exception as e:\n'
        f'  print("FAIL:{str(e)[:80]}")\n'
    )
    import base64 as b64
    enc = b64.b64encode(py.encode()).decode()
    logpath = f"/tmp/dl_ds_{name}.log"
    r(f"mkdir -p '{ldir}' && echo '{enc}' | base64 -d > /tmp/ds_{name}.py && nohup /usr/bin/python3 /tmp/ds_{name}.py > {logpath} 2>&1 &")
    print(f"  📦 {name}: datasets.load_dataset方式启动")

# 检查wget下载状态
time.sleep(5)
print("\n--- wget下载状态 ---")
for item in downloads[:6]:
    name = item["name"]
    status = r(f"test -f /tmp/dl_{name}.log && tail -1 /tmp/dl_{name}.log || echo '(无日志)'")
    sz = r(f"ls -lh {item['dir']}/{name}.download 2>/dev/null | awk '{{print $5}}'")
    print(f"  {name:25s}: {sz:>10s} {status[-60:] if status else ''}")

disk = r("df -h NAS_VOLUME/ | tail -1")
print(f"\n💾 {disk}")

ssh.close()
