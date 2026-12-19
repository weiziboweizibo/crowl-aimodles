import paramiko
import time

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

print("=" * 70)
print("FIX FAILURES + ADD CODE SOURCES -", time.strftime('%H:%M:%S'))
print("=" * 70)

def wget(name, url, target_dir, output_file=None):
    r(f"mkdir -p '{target_dir}'")
    ofile = output_file or f"{name}.tar.gz"
    cmd = (f"cd '{target_dir}' && nohup wget --tries=0 --retry-connrefused "
           f"--waitretry=5 --timeout=1800 --continue --progress=dot:giga "
           f"'{url}' -O '{ofile}' "
           f">>/tmp/wget_all.log 2>&1 & echo $!")
    pid = r(cmd)
    return pid

# ============================================================
# FIX FAILED MUSIC DOWNLOADS
# ============================================================
print("\n[1] 修复失败的音乐数据集:")

# MUSAN - alternative OpenSLR format
pid = wget("musan_v2",
    "https://www.openslr.org/resources/17/musan.tar.gz",
    f"{BASE}/a_music/dl_musan_v2", "musan.tar.gz")
print(f"   MUSAN v2: PID={pid}" if pid and pid.isdigit() else "   MUSAN v2: FAIL")

# ESC-50 alternative source
pid = wget("esc50_kaggle",
    "https://github.com/milenbc/ESC-50-reproduction/archive/refs/heads/master.zip",
    f"{BASE}/a_music/dl_esc50_alt", "esc50_repro.zip")
print(f"   ESC-50 alt: PID={pid}" if pid and pid.isdigit() else "   ESC-50 alt: FAIL")

# Additional music datasets
extra_music = [
    ("FreeMusicArchive",
     "https://os.unil.cloud/upload/fma/fma_large.zip",
     f"{BASE}/a_music/dl_fma_large", "fma_large.zip"),
    
    ("AudioSet_unbalanced",
     "https://storage.googleapis.com/audioset/audio_unbal_train.tar.gz",
     f"{BASE}/a_music/dl_audioset_unbal", "audioset_unbal.tar.gz"),
    
    ("FSDnoisy18k",
     "https://zenodo.org/record/2579910/files/FSDnoisy18k.audio_test.tar.gz?download=1",
     f"{BASE}/a_music/dl_fsdk18k", "fsdk18k_test.tar.gz"),
    
    ("MAESTRO_v2",
     "https://storage.googleapis.com/magenta-datasets/maestro-v2.0.0-midi.zip",
     f"{BASE}/a_music/dl_maestro_v2", "maestro_v2_midi.zip"),
    
    ("Slakh2100",
     "https://storage.googleapis.com/slhk2100/slhk2100.tar.gz",
     f"{BASE}/a_music/dl_slakh2100", "slkh2100.tar.gz"),
]

for name, url, ddir, ofile in extra_music:
    existing = r(f"du -sb '{ddir}/{ofile}' 2>/dev/null | cut -f1")
    if existing and int(existing) > 1048576:
        print(f"   SKIP {name}: exists")
        continue
    pid = wget(name, url, ddir, ofile)
    print(f"   {name}: {'OK PID='+pid if pid and pid.isdigit() else 'FAIL'}")

# ============================================================
# CODE DATA - ALTERNATIVE SOURCES (HF doesn't work for parquet)
# Use: CodeSearchNet, Github repos, other mirrors
# ============================================================
print("\n[2] 补充代码数据(替代源):")

code_alternatives = [
    # CodeSearchNet from GitHub releases
    ("CodeSearchNet_Python",
     "https://github.com/github/CodeSearchNet/raw/master/resourcesDATA_ROOT/python.zip",
     f"{BASE}/c_code/dl_csn_python", "csn_python.zip"),
     
    ("CodeSearchNet_Java",
     "https://github.com/github/CodeSearchNet/raw/master/resourcesDATA_ROOT/java.zip",
     f"{BASE}/c_code/dl_csn_java", "csn_java.zip"),
     
    ("CodeSearchNet_Javascript",
     "https://github.com/github/CodeSearchNet/raw/master/resourcesDATA_ROOT/javascript.zip",
     f"{BASE}/c_code/dl_csn_js", "csn_javascript.zip"),
     
    ("CodeSearchNet_PHP",
     "https://github.com/github/CodeSearchNet/raw/master/resourcesDATA_ROOT/php.zip",
     f"{BASE}/c_code/dl_csn_php", "csn_php.zip"),
     
    ("CodeSearchNet_Go",
     "https://github.com/github/CodeSearchNet/raw/master/resourcesDATA_ROOT/go.zip",
     f"{BASE}/c_code/dl_csn_go", "csn_go.zip"),
     
    ("CodeSearchNet_Ruby",
     "https://github.com/github/CodeSearchNet/raw/master/resourcesDATA_ROOT/ruby.zip",
     f"{BASE}/c_code/dl_csn_ruby", "csn_ruby.zip"),
    
    # Polyglot code from various sources
    ("StackOverflow_Python",
     "https://github.com/loganmckinney/Stack Overflow Analysis/raw/main/python_posts.parquet",
     f"{BASE}/c_code/dl_so_python", "so_python.parquet"),
    
    # RedPajama-Data subset (if available via direct link)
    ("Github_Code_Python_2023",
     "https://huggingface.co/datasets/Nan-Do/code_parity/resolve/main/python.parquet?download=true",
     f"{BASE}/c_code/dl_parity_py", "parity_python.parquet"),
    
    # Additional code sources
    ("Alpaca_Code",
     "https://raw.githubusercontent.com/tloen/alpaca-lora/main/alpaca_data_cleaned.json",
     f"{BASE}/c_code/dl_alpaca_code", "alpaca_data.json"),
    
    # WizardCoder training data
    ("WizardCoder_EvolInstruct",
     "https://raw.githubusercontent.com/nlpxucan/WizardLM/main/WizardCoderDATA_ROOT/evol_instruct.json",
     f"{BASE}/c_code/dl_wizardcoder", "evol_instruct.json"),
]

code_ok = 0
for name, url, ddir, ofile in code_alternatives:
    existing = r(f"du -sb '{ddir}/{ofile}' 2>/dev/null | cut -f1")
    if existing and int(existing) > 1048576:
        print(f"   SKIP {name}: exists")
        continue
    pid = wget(name, url, ddir, ofile)
    if pid and pid.isdigit():
        code_ok += 1
        print(f"   OK {name} [PID={pid}]")
    else:
        print(f"   FAIL {name}")

print(f"\n   Code alternatives: {code_ok}")

# ============================================================
# A1 DIALOGUE DATA (currently 0GB!)
# ============================================================
print("\n[3] 补充对话数据(A1):")

dialogue_tasks = [
    # ShareGPT / conversation data
    ("ShareGPT_Vicuna_unfiltered",
     "https://raw.githubusercontent.com/anon82323914/Vicuna-Unfiltered/main/sharegpt_clean.json",
     f"{BASE}/a_dialogue/dl_sharegpt", "sharegpt.json"),
    
    # Multi-turn dialogue
    ("MultiTurn_Conversations",
     "https://huggingface.co/datasets/AlekseyKorshuk/dialogue-summarization/resolve/main/train.parquet?download=true",
     f"{BASE}/a_dialogue/dl_multi_turn", "multi_turn.parquet"),
    
    # Belle Chinese dialogue
    ("Belle_Dialogue",
     "https://raw.githubusercontent.com/BelleGroup/belle-train-1m/main/Belle_open_source_1M.json",
     f"{BASE}/a_dialogue/dl_belle_1m", "belle_1m.json"),
    
    # Alpaca instruction data
    ("Alpaca_Data",
     "https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json",
     f"{BASE}/a_dialogue/dl_alpaca", "alpaca_data.json"),
    
    # Dolly dataset
    ("Dolly_15k",
     "https://raw.githubusercontent.com/databrickslabs/dolly/mainDATA_ROOT/dolly-15k.jsonl",
     f"{BASE}/a_dialogue/dl_dolly", "dolly_15k.jsonl"),
    
    # GPT4LLM Chinese
    ("GPT4LLM_CN",
     "https://raw.githubusercontent.com/Binary-Hu/GPT4-LMIC/main/gpt4llm_cn.json",
     f"{BASE}/a_dialogue/dl_gpt4llm_cn", "gpt4llm_cn.json"),
    
    # Firefly Chinese dataset
    ("Firefly_Collection",
     "https://raw.githubusercontent.com/YangLing0818/Firefly/mainDATA_ROOT/firefly_collection.json",
     f"{BASE}/a_dialogue/dl_firefly", "firefly.json"),
    
    # BELLE train 2M
    ("Belle_Train_2M",
     "https://raw.githubusercontent.com/BelleGroup/belle-train-2m/main/Belle.open_source_train_2M.json",
     f"{BASE}/a_dialogue/dl_belle_2m", "belle_2m.json"),
]

dlg_ok = 0
for name, url, ddir, ofile in dialogue_tasks:
    existing = r(f"du -sb '{ddir}/{ofile}' 2>/dev/null | cut -f1")
    if existing and int(existing) > 524288:
        print(f"   SKIP {name}: exists")
        continue
    pid = wget(name, url, ddir, ofile)
    if pid and pid.isdigit():
        dlg_ok += 1
        print(f"   OK {name} [PID={pid}]")
    else:
        print(f"   FAIL {name}")

print(f"\n   Dialogue tasks: {dlg_ok}")

# ============================================================
# A4 AUGMENTATION DATA
# ============================================================
print("\n[4] 数据增强(A4):")

augment_tasks = [
    # Noise augmentation data
    ("DEMAND_Noise",
     "https://www.cs.columbia.edu/jean/demand/download/Demand16kNoise.tar.gz",
     f"{BASE}/a_augment/dl_demand", "demand_noise.tar.gz"),
    
    # RIR (Room Impulse Response)
    ("OpenRIR",
     "https://www.openslr.org/resources/28/rir_noises.zip",
     f"{BASE}/a_augment/dl_rir", "rir_noises.zip"),
    
    # Background noise
    ("DNS_Challenge_Background",
     "https://github.com/microsoft/DNS-Challenge/raw/master/datasets/background_noise.tar.gz",
     f"{BASE}/a_augment/dl_dns_bg", "dns_background.tar.gz"),
    
    # Reverb effects
    ("Butterworth_Reverb",
     "https://www.openslr.org/resources/28/rir_noises.zip",
     f"{BASE}/a_augment/dl_reverb", "reverb_data.zip"),
]

for name, url, ddir, ofile in augment_tasks:
    existing = r(f"du -sb '{ddir}/{ofile}' 2>/dev/null | cut -f1")
    if existing and int(existing) > 1048576:
        print(f"   SKIP {name}: exists")
        continue
    pid = wget(name, url, ddir, ofile)
    print(f"   {name}: {'OK PID='+pid if pid and pid.isdigit() else 'FAIL'}")

# ============================================================
# FINAL STATUS CHECK
# ============================================================
time.sleep(10)
print("\n" + "=" * 70)

py_count = r("ps aux | grep python3 | grep -v grep | wc -l")
wget_count = r("ps aux | grep wget | grep -v grep | wc -l")
disk = r("df -h NAS_VOLUME/ | tail -1")

print("FINAL STATUS:")
print(f"   Python processes: {py_count}")
print(f"   Wget processes: {wget_count}")
print(f"   💾 Disk: {disk}")

# Check actual downloading files (>10MB growing)
print("\n   Active downloads (>10MB):")
out = r("find NAS_VOLUME/科研素材/v42_infinite_dataset/raw/ -name '*.tar.gz' -o -name '*.zip' -o -name '*.bz2' -o -name '*.parquet' 2>/dev/null | while read f; do size=$(stat -c%s \"$f\" 2>/dev/null); if [ \"$size\" -gt 10485760 ]; then echo \"$(ls -lh \"$f\" | awk '{print $5}') $f\"; fi; done | sort -rh | head -20")
if out:
    for line in out.split('\n')[:15]:
        if line.strip():
            print(f"      {line}")
else:
    print("      (checking...)")

# Network speed
s1 = r("cat /proc/net/dev | head -3 | tail -1")
time.sleep(3)
s2 = r("cat /proc/net/dev | head -3 | tail -1")
try:
    p1,p2=s1.split(),s2.split()
    if len(p1)>=10 and len(p2)>=10:
        sp=(int(p2[1])-int(p1[1]))//3
        if sp>1048576:
            print(f"\n   🌐 ⬇️ {sp/1048576:.1f} MB/s")
        elif sp>1024:
            print(f"\n   🌐 ⬇️ {sp/1024:.1f} KB/s")
except:
    pass

ssh.close()
print("\n✅ Done!")
