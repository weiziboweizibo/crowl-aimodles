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
print("FIX + RESTART MONITOR -", time.strftime('%H:%M:%S'))
print("=" * 65)

# Fixed master script v2 - fixed dialogue KeyError
master_v2 = '''import os, time, subprocess, signal, sys

BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw"
LOGDIR = "NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs"
MONLOG = "NAS_VOLUME/科研素材/v42_infinite_dataset/monitor.log"

def log(msg):
    ts = time.strftime("%H:%M:%S")
    with open(MONLOG, "a") as f:
        f.write(f"[{ts}] {msg}\\n")
    print(f"[{ts}] {msg}", flush=True)

def sh(cmd, timeout=30):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip()
    except:
        return ""

def du(path):
    result = sh(f"du -sb '{path}' 2>/dev/null | cut -f1", timeout=20)
    try:
        return int(result) if result else 0
    except:
        return 0

def count_procs(name):
    result = sh(f"ps aux | grep '{name}' | grep -v grep | wc -l")
    try:
        return int(result) if result else 0
    except:
        return 0

def launch_wget(name, url, target_dir, output_file=None):
    os.makedirs(target_dir, exist_ok=True)
    ofile = output_file or f"{name}.tar.gz"
    full_path = os.path.join(target_dir, ofile)
    
    # Check existing file size
    if os.path.exists(full_path) and os.path.getsize(full_path) > 104857600:
        sz_mb = os.path.getsize(full_path) / 1048576
        pc = count_procs(ofile.replace(".","\\."))
        if pc > 0:
            log(f"ACTIVE {name}: {sz_mb:.0f}MB downloading")
            return False
        log(f"COMPLETE {name}: {sz_mb:.0f}MB done")
        return False
    
    cmd = f"cd '{target_dir}' && nohup wget --tries=50 --retry-connrefused --waitretry=5 --timeout=1800 --continue '{url}' -O '{ofile}' >>{LOGDIR}/wg_{name}.log 2>&1 & echo $!"
    pid = sh(cmd)
    if pid and pid.isdigit():
        log(f"WGET OK {name} PID={pid}")
        return True
    log(f"WGET FAIL {name}")
    return False

# All download sources organized by category
DOWNLOADS = {
    "music": {
        "dir": f"{BASE}/a_music",
        "target_gb": 150,
        "sources": [
            ("maestro_audio", "https://storage.googleapis.com/magenta-datasets/maestro-v3.0.0.zip"),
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
    },
    "code": {
        "dir": f"{BASE}/c_code",
        "target_gb": 350,
        "sources": [
            ("csn_python", "https://github.com/github/CodeSearchNet/raw/master/resourcesDATA_ROOT/python.zip"),
            ("csn_java", "https://github.com/github/CodeSearchNet/raw/master/resourcesDATA_ROOT/java.zip"),
            ("csn_javascript", "https://github.com/github/CodeSearchNet/raw/master/resourcesDATA_ROOT/javascript.zip"),
            ("csn_php", "https://github.com/github/CodeSearchNet/raw/master/resourcesDATA_ROOT/php.zip"),
            ("csn_go", "https://github.com/github/CodeSearchNet/raw/master/resourcesDATA_ROOT/go.zip"),
            ("csn_ruby", "https://github.com/github/CodeSearchNet/raw/master/resourcesDATA_ROOT/ruby.zip"),
            ("csn_cpp", "https://github.com/github/CodeSearchNet/raw/master/resourcesDATA_ROOT/cpp.zip"),
        ]
    },
    "augment": {
        "dir": f"{BASE}/a_augment",
        "target_gb": 100,
        "sources": [
            ("demand_noise", "https://www.cs.columbia.edu/jean/demand/download/Demand16kNoise.tar.gz"),
            ("rir_noises", "https://www.openslr.org/resources/28/rir_noises.zip"),
            ("dns_challenge_bg", "https://github.com/microsoft/DNS-Challenge/raw/master/datasets/background_noise.tar.gz"),
        ]
    },
    "dialect_extra": {
        "dir": f"{BASE}/d_dialects",
        "target_gb": 9999,
        "sources": [
            ("golos_corpus", "https://github.com/buriy/golos-corpus/archive/refs/heads/main.zip"),
            ("voxlingua107", "https://github.com/speechbrain/VoxLingua107/archive/refs/heads/main.zip"),
            ("globalphone_ru", "https://www.openslr.org/resources/89/Russian.tar.gz"),
            ("mls_dutch", "https://www.openslr.org/resources/94/mls_dutch.tar.gz"),
            ("mls_italian", "https://www.openslr.org/resources/94/mls_italian.tar.gz"),
            ("mls_spanish", "https://www.openslr.org/resources/94/mls_spanish.tar.gz"),
            ("mls_portuguese", "https://www.openslr.org/resources/94/mls_portuguese.tar.gz"),
        ]
    }
}

EXTRA_PHASES = [
    (f"{BASE}/b_text", "B-Txt"),
    (f"{BASE}/d_dialects", "D-Dialect"),
    (f"{BASE}/a_a1_zh_dialogue", "A-ZhDlg"),
    (f"{BASE}/a_a1_en_dialogue", "A-EnDlg"),
    (f"{BASE}/a_a1_multi_dialogue", "A-MultiDlg"),
    (f"{BASE}/a2_tts_parallel", "A2-TTS"),
]

def check_and_download():
    total_launched = 0
    for cat, cfg in DOWNLOADS.items():
        ddir = cfg["dir"]
        target = cfg["target_gb"]
        current_gb = du(ddir) / 1073741824
        pct = min(100, current_gb / target * 100) if target > 0 else 100
        
        if current_gb < target * 0.95 * 1073741024 / 1073741824:
            log(f"GAP [{cat}]: {current_gb:.1f}GB/{target}GB ({pct:.0f}%)")
            for name, url in cfg["sources"]:
                ofile = None
                for ext in [".tar.gz", ".zip", ".bz2"]:
                    if ext in url.lower():
                        ofile = f"{name}{ext}"
                        break
                if not ofile:
                    ofile = f"{name}.tar.gz"
                tdir = f"{ddir}/wget_{name}"
                if launch_wget(name, url, tdir, ofile):
                    total_launched += 1
                    time.sleep(2)
        else:
            log(f"OK [{cat}]: {current_gb:.1f}GB/{target}GB ({pct:.0f}%)")
    return total_launched

def monitor_loop():
    log("="*55)
    log("AUTO-MONITOR V2 STARTED")
    log(f"PID={os.getpid()}")
    
    cycle = 0
    while True:
        cycle += 1
        log(f"\\n=== CYCLE #{cycle} ===")
        
        # Process counts
        wg_cnt = count_procs("wget")
        py_cnt = count_procs("python3.*dl_") + count_procs("python3.*ds_") + count_procs("auto_monitor")
        log(f"PROCS: wget={wg_cnt}, python={py_cnt}")
        
        # Disk
        disk_line = sh("df -h NAS_VOLUME/ | tail -1")
        log(f"DISK: {disk_line}")
        
        # Main phases
        total_gb = 0
        for cat, cfg in DOWNLOADS.items():
            ddir = cfg["dir"]
            sz = du(ddir)
            gb = sz / 1073741824
            total_gb += gb
            tgt = cfg["target_gb"]
            if tgt < 9999:
                bar_len = min(20, int(gb/tgt*20)) if tgt>0 else 20
                bar = "#"*bar_len + "-"*(20-bar_len)
                log(f"  {cat.upper():14s}: {gb:>8.1f}GB /{tgt:>4d}GB [{bar}]")
            else:
                log(f"  {cat.upper():14s}: {gb:>8.1f}GB")
        
        # Extra phases
        for edir, ename in EXTRA_PHASES:
            esz = du(edir)
            egb = esz / 1073741824
            total_gb += egb
            log(f"  {ename:14s}: {egb:>8.1f}GB")
        
        log(f"TOTAL: {total_gb:.1f} GB ({total_gb/1024:.2f} TB)")
        
        # Launch missing
        n = check_and_download()
        if n > 0:
            log(f"LAUNCHED {n} new downloads")
        
        # Speed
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
        
        # Active files >10MB
        active = sh(f"""find {BASE} -type f \\( -name '*.tar.gz' -o -name '*.zip' -o -name '*.bz2' \\) -size +10M 2>/dev/null | while read f; do
sz=$(stat -c%s "$f"); fn=$(basename "$f"); echo "${{sz}}|${{fn}}"
done | sort -rn | head -12""")
        if active:
            log("FILES:")
            for line in active.split("\\n"):
                if "|" in line:
                    sf=line.split("|",1)
                    sb=int(sf[0]) if sf[0].isdigit() else 0
                    ss=f"{sb/1048576:.0f}MB" if sb<1073741824 else f"{sb/1073741824:.1f}GB"
                    log(f"  {ss:>7} {sf[1]}")
        
        log(f"Sleep 90s...")
        time.sleep(90)

if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda s,f: sys.exit(0))
    try:
        monitor_loop()
    except Exception as e:
        log(f"FATAL: {e}")
        import traceback
        log(traceback.format_exc())
'''

# Upload fixed script
enc = base64.b64encode(master_v2.encode()).decode()
r(f"echo '{enc}'|base64 -d>{LOGDIR}/auto_monitor_v2.py && chmod +x {LOGDIR}/auto_monitor_v2.py")

# Kill old monitor
r("pkill -f auto_monitor 2>/dev/null; sleep 1")

# Clear log and start new
r(f">{MONITOR_LOG}")
r(f"nohup /usr/bin/python3 {LOGDIR}/auto_monitor_v2.py>>{MONITOR_LOG} 2>&1 &")
time.sleep(5)

# Verify
pid_check = r("ps aux | grep auto_monitor_v2 | grep -v grep")
if pid_check:
    parts = pid_check.split()
    print(f"\n✅ Monitor V2 STARTED! PID={parts[1]}")
else:
    print("\n❌ Failed to start, checking error...")
    err_log = r(f"tail -20 {MONITOR_LOG}")
    print(err_log)

# Show initial output
log_out = r(f"head -50 {MONITOR_LOG}", timeout=10)
if log_out:
    for line in log_out.split('\n'):
        print(f"   {line}")

ssh.close()
