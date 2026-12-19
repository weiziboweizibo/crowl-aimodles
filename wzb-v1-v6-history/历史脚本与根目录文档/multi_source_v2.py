import paramiko
import time

NAS = "REDACTED_NAS_HOST"
USER = "REDACTED_USER"
PASS = "REDACTED_PASSWORD"
BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(NAS, username=USER, password=PASS, timeout=15)

def r(cmd, t=20):
    try:
        i, o, e = ssh.exec_command(cmd, timeout=t)
        return o.read().decode('utf-8', errors='replace').strip()
    except:
        return "(timeout)"

print("=== 修复 + 补充下载 ===\n")

# 修复失败的4个
fixes = [
    ("ESC-50", "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip", f"{BASE}/a_music/esc50_github"),
    ("MUSAN", "https://www.openslr.org/resources/17/musan.tar.gz", f"{BASE}/a2_tts_parallel/musan_raw"),
    # CodeParrot直接用HF单文件
    ("CodeParrot-train", "https://huggingface.co/loubnabnl/codeparrot-clean/resolve/mainDATA_ROOT/train.parquet?download=true", f"{BASE}/c_code/codeparrot_hf_file"),
    # 补充更多音乐数据集
    ("NSynth", "https://github.com/SonyAI/NSynth/archive/refs/heads/master.zip", f"{BASE}/a_music/nsynth_github"),
    ("AudioCaps", "https://github.com/AudioCaps/audio-capsules/archive/refs/heads/master.zip", f"{BASE}/a_music/audiocaps_github"),
    ("MAESTRO", "https://github.com/magenta/maestro/archive/refs/heads/master.zip", f"{BASE}/a_music/maestro_github"),
    ("FSDnoisy18k", "https://github.com/qiuqiangkong/FSDnoisy18k/archive/master.zip", f"{BASE}/a_music/fsdnoisy18k_github"),
    # 更多代码数据集
    ("CodeXGLUE-python", "https://huggingface.co/microsoft/CodeXGLUE/resolve/main/UnitTest/Data/unit_test/python/test.json", f"{BASE}/c_code/codexglue_py"),
    # 中文文本补充
    ("Wudao-text", "https://huggingface YeungNLP/wudao-text archive main.zip", f"{BASE}/b_text/wudao_github"),
]

for name, url, ddir in fixes:
    r(f"mkdir -p '{ddir}'")
    pid = r(f"cd '{ddir}' && nohup wget --timeout=1800 --tries=3 -q '{url}' -O '{name}.dl' > /tmp/dl_fix_{name}.log 2>&1 & echo $!")
    icon = "✅" if pid and pid.isdigit() else "❌"
    print(f"  {icon} {name}")

# datasets库方式(修复语法错误)
ds_list = [
    ("google/fleurs", f"{BASE}/d_dialects/fleurs_ds", "fleurs_ds"),
    ("mozilla-foundation/common_voice_11_0", f"{BASE}/d_dialects/cv11_ds", "cv11_ds"),
    ("liyucheng/blog_zh", f"{BASE}/b_text/blogzh_ds", "blogzh_ds"),
]

import base64 as b64mod
for repo, ldir, name in ds_list:
    py = (
        'import os\n'
        'os.environ["HF_ENDPOINT"]="https://hf-mirror.com"\n'
        'os.environ["HF_HUB_ENABLE_HF_TRANSFER"]="0"\n'
        'try:\n'
        '  from datasets import load_dataset\n'
        f'  ds=load_dataset("{repo}",trust_remote_code=True)\n'
        f'  ds.save_to_disk("{ldir}")\n'
        f'  print("OK:"+str(len(ds) if hasattr(ds,\"__len__\") else \"loaded\")\n'
        'except Exception as ex:\n'
        '  print("FAIL:"+str(ex)[:80])\n'
    )
    enc = b64mod.b64encode(py.encode()).decode()
    r(f"mkdir -p '{ldir}' && echo '{enc}' | base64 -d > /tmp/ds_{name}.py && nohup /usr/bin/python3 /tmp/ds_{name}.py > /tmp/ds_{name}.log 2>&1 &")
    print(f"  📦 {name}: datasets库方式")

# 检查所有wget状态
time.sleep(5)
print("\n=== 下载状态 ===")
check_names = ["GTZAN-genres","UrbanSound8K","AudioMNIST","RAVDESS","LJSpeech",
                "VCTK-Corpus","CMU-ARCTIC","AISHELL-3","CommonVoice-corpus-13",
                "ESC-50","MUSAN","NSynth","AudioCaps"]
for name in check_names:
    if name == "GTZAN-genres": ddir = f"{BASE}/a_music/fma_github"
    elif name == "UrbanSound8K": ddir = f"{BASE}/a_music/urbansound8k_github"
    elif name == "AudioMNIST": ddir = f"{BASE}/a_music/audiomnist_github"
    elif name == "RAVDESS": ddir = f"{BASE}/a_music/ravdess_github"
    elif name == "LJSpeech": ddir = f"{BASE}/a2_tts_parallel/ljspeech_raw"
    elif name == "VCTK-Corpus": ddir = f"{BASE}/a2_tts_parallel/vctk_raw"
    elif name == "CMU-ARCTIC": ddir = f"{BASE}/a2_tts_parallel/cmu_arctic_raw"
    elif name == "AISHELL-3": ddir = f"{BASE}/d_dialects/aishell3_raw"
    elif name == "CommonVoice-corpus-13": ddir = f"{BASE}/d_dialects/cv13_raw"
    elif name == "ESC-50": ddir = f"{BASE}/a_music/esc50_github"
    elif name == "MUSAN": ddir = f"{BASE}/a2_tts_parallel/musan_raw"
    elif name == "NSynth": ddir = f"{BASE}/a_music/nsynth_github"
    elif name == "AudioCaps": ddir = f"{BASE}/a_music/audiocaps_github"
    
    fname = name.replace("-genres","").replace("-corpus-13","").replace("-Coprus","")
    sz = r(f"ls -lh {ddir}/{fname}.dl 2>/dev/null || ls -lh {ddir}/{name}.dl 2>/dev/null || ls -lh {ddir}/{name}.download 2>/dev/null | awk '{{print $5}}'")
    dl_log = r(f"tail -1 /tmp/dl_fix_{name}.log 2>/dev/null || tail -1 /tmp/dl_{name}.log 2>/dev/null || echo ''")
    print(f"  {name:25s}: {sz:>10s} {dl_log[-50:]}")

disk = r("df -h NAS_VOLUME/ | tail -1")
print(f"\n💾 {disk}")
procs = r("ps aux | grep wget | grep -v grep | wc -l")
print(f"🔄 wget进程数: {procs}")

ssh.close()
