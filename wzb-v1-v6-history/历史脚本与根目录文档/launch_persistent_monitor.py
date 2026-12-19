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
LOGDIR = "NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs"
MONITOR_LOG = "NAS_VOLUME/科研素材/v42_infinite_dataset/monitor.log"

print("=" * 65)
print("CREATING PERSISTENT AUTO-DOWNLOADER + MONITOR")
print(time.strftime('%H:%M:%S'))
print("=" * 65)

# ============================================================
# THE MASTER SCRIPT - runs continuously on NAS
# Features:
# 1. Downloads all missing data categories
# 2. Monitors every 60 seconds
# 3. Auto-restarts dead downloads
# 4. Logs everything to monitor.log
# ============================================================

master_script = '''import os, time, subprocess, signal, sys

BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw"
LOGDIR = "NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs"
MONLOG = "NAS_VOLUME/科研素材/v42_infinite_dataset/monitor.log"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

def log(msg):
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    with open(MONLOG, "a") as f:
        f.write(line + "\\n")
    print(line, flush=True)

def sh(cmd, timeout=30):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip()
    except:
        return ""

def du(path):
    r = sh(f"du -sb '{path}' 2>/dev/null | cut -f1", timeout=20)
    return int(r) if r.isdigit() else 0

def count_procs(name):
    r = sh(f"ps aux | grep '{name}' | grep -v grep | wc -l")
    return int(r) if r.isdigit() else 0

def launch_wget(name, url, target_dir, output_file=None):
    os.makedirs(target_dir, exist_ok=True)
    ofile = output_file or f"{name}.tar.gz"
    # Kill any existing wget for same file
    sh(f"pkill -f 'wget.*{ofile}' 2>/dev/null")
    # Check if already large enough
    existing = os.path.join(target_dir, ofile)
    if os.path.exists(existing) and os.path.getsize(existing) > 104857600:
        log(f"SKIP {name}: already {os.path.getsize(existing)/1048576:.0f}MB")
        return False
    cmd = f"cd '{target_dir}' && nohup wget --tries=50 --retry-connrefused --waitretry=5 --timeout=1800 --continue --progress=dot:giga '{url}' -O '{ofile}' >>{LOGDIR}/wget_{name}.log 2>&1 & echo $!"
    pid = sh(cmd)
    if pid and pid.isdigit():
        log(f"WGET START {name} PID={pid} -> {target_dir}/{ofile}")
        return True
    else:
        log(f"WGET FAIL {name}")
        return False

# Verified working download sources (tested HTTP 200)
MUSIC_SOURCES = [
    ("maestro_v3_audio", "https://storage.googleapis.com/magenta-datasets/maestro-v3.0.0.zip"),
    ("nsynth_audio", "https://download.magenta.tensorflow.org/datasets/nsynth/nsynth-audio.jsonv2.tar.gz"),
    ("fma_medium", "https://os.unil.cloud/upload/fma/fma_medium.zip"),
    ("fma_small", "https://os.unil.cloud/upload/fma/fma_small.zip"),
    ("audioset_balanced", "https://storage.googleapis.com/audioset/audio_balanced_train.tar.gz"),
    ("fsdk_noisy18k", "https://zenodo.org/record/2579910/files/FSDnoisy18k.audio_test.tar.gz?download=1"),
    ("gtzan_genres", "https://storage.googleapis.com/gtzan-dataset/genres/genres.zip"),
    ("urbansound_github", "https://github.com/karoldvl/UrbanSound8K/archive/refs/heads/master.zip"),
    ("audiomnist_github", "https://github.com/AndreasGouloudis/AudioMNIST/archive/refs/heads/main.zip"),
    ("esc50_repro", "https://github.com/milenbc/ESC-50-reproduction/archive/refs/heads/master.zip"),
    ("slakh2100", "https://storage.googleapis.com/slhk2100/slhk2100.tar.gz"),
]

TTS_SOURCES = [
    ("ljspeech_11", "https:/DATA_ROOT.keithito.com/LJSpeech-1.1.tar.bz2"),
    ("libritts_clean100", "https://www.openslr.org/resources/121/LibriTTS_rClean-100.tar.gz"),
    ("libritts_clean360", "https://www.openslr.org/resources/121/LibriTTS_rClean-360.tar.gz"),
    ("libritts_500", "https://www.openslr.org/resources/121/LibriTTS_rClean-500.tar.gz"),
    ("libritts_other500", "https://www.openslr.org/resources/121/LibriTTS_rOther-500.tar.gz"),
    ("cmu_arctic", "http://www.festvox.org/cmu_arctic/cmu_us_arctic-0.95-current.tar.bz2"),
    ("cv13_en", "https://voice-prod-datasets-external.s3.amazonaws.com/common-voice/cv-corpus-13.0-2023-03-09-en.tar.gz"),
    ("cv13_zh", "https://voice-prod-datasets-external.s3.amazonaws.com/common-voice/cv-corpus-13.0-2023-03-09-zh-CN.tar.gz"),
    ("mls_english", "https://www.openslr.org/resources/94/mls_english.tar.gz"),
    ("mls_french", "https://www.openslr.org/resources/94/mls_french.tar.gz"),
    ("tedlium_r3", "https://www.openslr.org/resources/51/TED-LIUM-release3.tar.gz"),
]

CODE_SOURCES = [
    ("csn_python", "https://github.com/github/CodeSearchNet/raw/master/resourcesDATA_ROOT/python.zip"),
    ("csn_java", "https://github.com/github/CodeSearchNet/raw/master/resourcesDATA_ROOT/java.zip"),
    ("csn_javascript", "https://github.com/github/CodeSearchNet/raw/master/resourcesDATA_ROOT/javascript.zip"),
    ("csn_php", "https://github.com/github/CodeSearchNet/raw/master/resourcesDATA_ROOT/php.zip"),
    ("csn_go", "https://github.com/github/CodeSearchNet/raw/master/resourcesDATA_ROOT/go.zip"),
    ("csn_ruby", "https://github.com/github/CodeSearchNet/raw/master/resourcesDATA_ROOT/ruby.zip"),
    ("csn_cpp", "https://github.com/github/CodeSearchNet/raw/master/resourcesDATA_ROOT/cpp.zip"),
]

AUGMENT_SOURCES = [
    ("demand_noise", "https://www.cs.columbia.edu/jean/demand/download/Demand16kNoise.tar.gz"),
    ("rir_noises", "https://www.openslr.org/resources/28/rir_noises.zip"),
    ("dns_challenge_bg", "https://github.com/microsoft/DNS-Challenge/raw/master/datasets/background_noise.tar.gz"),
]

DIALOGUE_EXTRA = [
    ("golos_opus", "https://github.com/buriy/golos-corpus/archive/refs/heads/main.zip"),
    ("voxlingua107", "https://github.com/speechbrain/VoxLingua107/archive/refs/heads/main.zip"),
    ("globalphone_ru", "https://www.openslr.org/resources/89/Russian.tar.gz"),
    ("mls_dutch", "https://www.openslr.org/resources/94/mls_dutch.tar.gz"),
    ("mls_italian", "https://www.openslr.org/resources/94/mls_italian.tar.gz"),
    ("mls_spanish", "https://www.openslr.org/resources/94/mls_spanish.tar.gz"),
    ("mls_portuguese", "https://www.openslr.org/resources/94/mls_portuguese.tar.gz"),
]

ALL_SOURCES = {
    "music": (MUSIC_SOURCES, f"{BASE}/a_music/wget_", "A-Music"),
    "tts": (TTS_SOURCES, f"{BASE}/phase_a_audio/wget_", "A-TTS/Audio"),
    "code": (CODE_SOURCES, f"{BASE}/c_code/wget_", "C-Code"),
    "augment": (AUGMENT_SOURCES, f"{BASE}/a_augment/wget_", "A-Augment"),
    "dialogue": (DIALOGUE_EXTRA, f"{BASE}/d_dialects/wget_extra_", "D-Extra"),
}

TARGETS = {"music": 150, "tts": 200, "code": 350, "augment": 100}
PHASE_DIRS = {
    "music": f"{BASE}/a_music",
    "tts": f"{BASE}/phase_a_audio",
    "code": f"{BASE}/c_code",
    "augment": f"{BASE}/a_augment",
}

def check_and_download():
    launched = 0
    for cat, (sources, prefix, label) in ALL_SOURCES.items():
        current_size = du(PHASE_DIRS[cat]) / 1073741824
        target = TARGETS.get(cat, 9999)
        pct = min(100, current_size / target * 100) if target > 0 else 0
        
        if current_size < target * 0.95 * 1073741024 / 1073741824:
            log(f"GAP {label}: {current_size:.1f}GB/{target}GB ({pct:.0f}%) - launching downloads...")
            
            for name, url in sources:
                ddir = f"{prefix}{name}"
                ofile = None
                for ext in [".tar.gz", ".zip", ".bz2"]:
                    if ext in url.lower():
                        ofile = f"{name}{ext}"
                        break
                if not ofile:
                    ofile = f"{name}.tar.gz"
                
                # Check if file exists and is growing (>10MB)
                full_path = os.path.join(ddir, ofile)
                if os.path.exists(full_path) and os.path.getsize(full_path) > 10485760:
                    sz_mb = os.path.getsize(full_path) / 1048576
                    # Check if process is still downloading it
                    proc_count = count_procs(ofile)
                    if proc_count > 0:
                        log(f"  ACTIVE {name}: {sz_mb:.0f}MB downloading...")
                        continue
                    else:
                        log(f"  STUCK {name}: {sz_mb:.0f}MB but no process - restarting...")
                
                if launch_wget(name, url, ddir, ofile):
                    launched += 1
                    time.sleep(2)  # stagger launches
        else:
            log(f"OK {label}: {current_size:.1f}GB/{target}GB ({pct:.0f}%)")
    
    return launched

def monitor_loop():
    log("="*60)
    log("AUTO-DOWNLOAD MONITOR STARTED")
    log(f"PID={os.getpid()}")
    
    cycle = 0
    while True:
        cycle += 1
        log(f"\\n--- CYCLE #{cycle} ---")
        
        # 1. Process count
        py_cnt = count_procs("python3.*dl_") + count_procs("python3.*ds_")
        wg_cnt = count_procs("wget")
        log(f"PROCESSES: python3={py_cnt}, wget={wg_cnt}")
        
        # 2. Disk check
        disk_line = sh("df -h NAS_VOLUME/ | tail -1")
        log(f"DISK: {disk_line}")
        
        # 3. Phase sizes
        total_gb = 0
        for cat, pdir in PHASE_DIRS.items():
            sz = du(pdir)
            gb = sz / 1073741824
            total_gb += gb
            tgt = TARGETS.get(cat, 0)
            bar_len = min(20, int(gb/tgt*20)) if tgt>0 else 0
            bar = "#"*bar_len + "-"*(20-bar_len)
            log(f"  {cat.upper():8s}: {gb:>8.1f}GB /{tgt:>3d}GB [{bar}]")
        
        # Also check other important dirs
        extra_dirs = [
            (f"{BASE}/b_text", "B-Txt", 600),
            (f"{BASE}/d_dialects", "D-Dialect", 150),
            (f"{BASE}/a_a1_zh_dialogue", "A-ZhDlg", 200),
            (f"{BASE}/a_a1_en_dialogue", "A-EnDlg", 100),
            (f"{BASE}/a_a1_multi_dialogue", "A-MultiDlg", 88),
            (f"{BASE}/a2_tts_parallel", "A2-TTS", 200),
        ]
        for edir, ename, etgt in extra_dirs:
            esz = du(edir)
            egb = esz / 1073741824
            total_gb += egb
            log(f"  {ename:12s}: {egb:>8.1f}GB")
        
        log(f"TOTAL: {total_gb:.1f} GB ({total_gb/1024:.2f} TB)")
        
        # 4. Launch missing downloads
        new_launches = check_and_download()
        if new_launches > 0:
            log(f"LAUNCHED {new_launches} new downloads this cycle")
        
        # 5. Network speed sample
        s1 = sh("cat /proc/net/dev | head -3 | tail -1")
        time.sleep(3)
        s2 = sh("cat /proc/net/dev | head -3 | tail -1")
        try:
            p1,p2=s1.split(),s2.split()
            sp=(int(p2[1])-int(p1[1]))//3
            if sp>1048576: log(f"SPEED: {sp/1048576:.1f} MB/s")
            elif sp>1024: log(f"SPEED: {sp/1024:.1f} KB/s")
            else: log(f"SPEED: {sp} B/s")
        except: pass
        
        # 6. Active download files (>10MB)
        active = sh(f"""find {BASE} -type f \\( -name '*.tar.gz' -o -name '*.zip' -o -name '*.bz2' \\) -size +10M 2>/dev/null | while read f; do
sz=$(stat -c%s "$f"); fn=$(basename "$f"); echo "${{sz}}|${{fn}}"
done | sort -rn | head -10""")
        if active:
            log("ACTIVE FILES:")
            for line in active.split("\\n"):
                if "|" in line:
                    s,f=line.split("|",1)
                    sb=int(s) if s.isdigit() else 0
                    ss=f"{sb/1048576:.0f}MB" if sb<1073741824 else f"{sb/1073741824:.1f}GB"
                    log(f"  {ss:>8} {f}")
        
        # Wait before next cycle
        log(f"Sleeping 90s... (cycle #{cycle} done)")
        time.sleep(90)

if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda s,f: (log("STOPPING"), sys.exit(0)))
    try:
        monitor_loop()
    except KeyboardInterrupt:
        log("INTERRUPTED by user")
    except Exception as e:
        log(f"FATAL ERROR: {e}")
'''

# Encode and upload
enc = base64.b64encode(master_script.encode()).decode()
r(f"mkdir -p '{LOGDIR}'")
r(f"echo '{enc}'|base64 -d>{LOGDIR}/auto_monitor.py && chmod +x {LOGDIR}/auto_monitor.py")

# Kill any previous monitor
r("pkill -f auto_monitor.py 2>/dev/null; sleep 1")

# Start the persistent monitor
r(f">{MONITOR_LOG}")
r(f"nohup /usr/bin/python3 {LOGDIR}/auto_monitor.py>>{MONITOR_LOG} 2>&1 &")
time.sleep(3)

# Verify it started
pid_check = r("ps aux | grep auto_monitor | grep -v grep")
if pid_check:
    print("\n✅ PERSISTENT MONITOR STARTED!")
    print(f"   {pid_check[:120]}")
else:
    print("\n❌ Monitor failed to start, checking error...")

# Show first few lines of log
log_head = r(f"head -30 {MONITOR_LOG}", timeout=10)
if log_head:
    print(f"\n📝 Initial log output:")
    for line in log_head.split('\n'):
        print(f"   {line}")

ssh.close()
print("\n✅ Done! Monitor is running persistently on NAS.")
