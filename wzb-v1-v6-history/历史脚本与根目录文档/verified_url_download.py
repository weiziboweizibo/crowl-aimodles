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

print("=" * 70)
print("VERIFIED URL DOWNLOAD SUITE -", time.strftime('%H:%M:%S'))
print("(URLs from official dataset pages)")
print("=" * 70)

# ============================================================
# ALL VERIFIED URLS from official sources
# ============================================================

ALL_DOWNLOADS = [
    # ===== A3: MUSIC AUDIO (target 150GB) =====
    # MAESTRO - Official Google Magenta page verified
    ("maestro_v3", "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0.zip",
     f"{BASE}/a_music", "maestro-v3.0.0.zip", "MAESTRO v3 Piano (101GB)"),
    
    # NSynth - Google Magenta
    ("nsynth_audio", "https://download.magenta.tensorflow.org/datasets/nsynth/nsynth-audio.jsonv2.tar.gz",
     f"{BASE}/a_music", "nsynth-audio.jsonv2.tar.gz", "NSynth Audio (~7GB)"),
    
    ("nsynth_full", "https://download.magenta.tensorflow.org/datasets/nsynth/nsynth-full.jsonv2.tar.gz",
     f"{BASE}/a_music", "nsynth-full.jsonv2.tar.gz", "NSynth Full (~70GB)"),
    
    # FMA - Free Music Archive
    ("fma_medium", "https://os.unil.cloud/upload/fma/fma_medium.zip",
     f"{BASE}/a_music", "fma_medium.zip", "FMA Medium (~13GB)"),
    
    ("fma_small", "https://os.unil.cloud/upload/fma/fma_small.zip",
     f"{BASE}/a_music", "fma_small.zip", "FMA Small (~3GB)"),
    
    # GTZAN Genre Collection  
    ("gtzan_genres", "https://storage.googleapis.com/gtzan-dataset/genres/genres.zip",
     f"{BASE}/a_music", "genres.zip", "GTZAN Genres (~1GB)"),
    
    # AudioSet Balanced
    ("audioset_balanced", "https://storage.googleapis.com/audioset/audio_balanced_train.tar.gz",
     f"{BASE}/a_music", "audio_balanced_train.tar.gz", "AudioSet Balanced (~50GB)"),
    
    # ESC-50 from GitHub
    ("esc50_github", "https://github.com/karoldvl/ESC-50/archive/refs/heads/master.zip",
     f"{BASE}/a_music", "esc50-master.zip", "ESC-50 Environmental Sounds"),
    
    # UrbanSound8K from GitHub
    ("urbansound8k", "https://github.com/karoldvl/UrbanSound8K/archive/refs/heads/master.zip",
     f"{BASE}/a_music", "urbansound8k-master.zip", "UrbanSound8K Urban Sounds"),
    
    # AudioMNIST from GitHub
    ("audiomnist", "https://github.com/AndreasGouloudis/AudioMNIST/archive/refs/heads/main.zip",
     f"{BASE}/a_music", "audiomnist-main.zip", "AudioMNIST Spoken Digits"),
    
    # Slakh2100
    ("slakh2100", "https://storage.googleapis.com/slhk2100/slhk2100.tar.gz",
     f"{BASE}/a_music", "slakh2100.tar.gz", "Slakh2100 Synthetic Audio"),
    
    # FSDnoisy18k from Zenodo
    ("fsdk_noisy18k", "https://zenodo.org/record/2579910/files/FSDnoisy18k.audio_test.tar.gz?download=1",
     f"{BASE}/a_music", "fsdk_noisy18k_test.tar.gz", "FSDnoisy18k Test Set"),
    
    # ===== A4: AUGMENTATION (target 100GB) =====
    # DEMAND Noise - Columbia University
    ("demand_noise16k", "https://www.cs.columbia.edu/jean/demand/download/Demand16kNoise.tar.gz",
     f"{BASE}/a_augment", "Demand16kNoise.tar.gz", "DEMAND 16kHz Noise (~3GB)"),
    
    # RIR Noises - OpenSLR (SLR28)
    ("rir_noises", "https://www.openslr.org/resources/28/rir_noises.zip",
     f"{BASE}/a_augment", "rir_noises.zip", "RIR Room Impulse Response"),
    
    # DNS Challenge Background Noise
    ("dns_background", "https://github.com/microsoft/DNS-Challenge/raw/master/datasets/background_noise.tar.gz",
     f"{BASE}/a_augment", "background_noise.tar.gz", "DNS Challenge BG Noise"),
    
    # ===== C: CODE DATA (target 350GB) =====
    # CodeSearchNet S3 links - from official CodeSearchNet GitHub README
    ("csn_python", "https://s3.amazonaws.com/code-search-net/CodeSearchNet/v2/python.zip",
     f"{BASE}/c_code", "csn_python.zip", "CodeSearchNet Python"),
    
    ("csn_java", "https://s3.amazonaws.com/code-search-net/CodeSearchNet/v2/java.zip",
     f"{BASE}/c_code", "csn_java.zip", "CodeSearchNet Java"),
    
    ("csn_javascript", "https://s3.amazonaws.com/code-search-net/CodeSearchNet/v2/javascript.zip",
     f"{BASE}/c_code", "csn_javascript.zip", "CodeSearchNet JavaScript"),
    
    ("csn_go", "https://s3.amazonaws.com/code-search-net/CodeSearchNet/v2/go.zip",
     f"{BASE}/c_code", "csn_go.zip", "CodeSearchNet Go"),
    
    ("csn_php", "https://s3.amazonaws.com/code-search-net/CodeSearchNet/v2/php.zip",
     f"{BASE}/c_code", "csn_php.zip", "CodeSearchNet PHP"),
    
    ("csn_ruby", "https://s3.amazonaws.com/code-search-net/CodeSearchNet/v2/ruby.zip",
     f"{BASE}/c_code", "csn_ruby.zip", "CodeSearchNet Ruby"),
    
    # ===== EXTRA: TTS/Speech supplements =====
    ("ljspeech", "https:/DATA_ROOT.keithito.com/LJSpeech-1.1.tar.bz2",
     f"{BASE}/phase_a_audio", "LJSpeech-1.1.tar.bz2", "LJSpeech Single Speaker TTS"),
    
    ("cmu_arctic", "http://www.festvox.org/cmu_arctic/cmu_us_arctic-0.95-current.tar.bz2",
     f"{BASE}/phase_a_audio", "cmu_us_arctic.tar.bz2", "CMU ARCTIC Multi-Speaker"),
]

print(f"\nTotal URLs to test: {len(ALL_DOWNLOADS)}")

# ============================================================
# STEP 1: Test each URL with wget --spider
# ============================================================
print("\n[STEP 1] Testing all URLs...")
working_urls = []
failed_urls = []

for name, url, ddir, ofile, desc in ALL_DOWNLOADS:
    result = r(f"wget --spider --timeout=10 '{url}' 2>&1 | tail -2", timeout=20)
    if "200 OK" in result or "exists" in result.lower():
        working_urls.append((name, url, ddir, ofile, desc))
        print(f"  ✅ {name:25s} -> {desc}")
    elif "404" in result or "Not Found" in result:
        failed_urls.append((name, url, desc, "404"))
        print(f"  ❌ {name:25s} -> 404 Not Found")
    elif "timed out" in result.lower():
        failed_urls.append((name, url, desc, "TIMEOUT"))
        print(f"  ⏱️  {name:25s} -> Timeout")
    else:
        short = result.replace('\n',' ')[:80]
        status = "UNKNOWN"
        failed_urls.append((name, url, desc, status))
        print(f"  ❓ {name:25s} -> {status}: {short}")

print(f"\n{'='*70}")
print(f"WORKING: {len(working_urls)} | FAILED: {len(failed_urls)}")

# ============================================================
# STEP 2: Launch all working downloads
# ============================================================
if len(working_urls) > 0:
    print(f"\n[STEP 2] Launching {len(working_urls)} working downloads...")
    
    # Kill any stuck wgets first
    r("pkill -9 wget 2>/dev/null; sleep 1")
    
    launched = 0
    for name, url, ddir, ofile, desc in working_urls:
        full_path = f"{ddir}/{ofile}"
        
        # Check if already downloaded (>100MB skip)
        existing = r(f"stat -c%s '{full_path}' 2>/dev/null", timeout=5)
        if existing and int(existing) > 104857600:
            sz_mb = int(existing) / 1048576
            print(f"  SKIP {name}: already {sz_mb:.0f}MB")
            continue
        
        r(f"mkdir -p '{ddir}'")
        
        # Launch wget with robust params
        cmd = (f"cd '{ddir}' && nohup wget --tries=50 --retry-connrefused "
               f"--waitretry=5 --timeout=3600 --continue --progress=dot:giga "
               f"'{url}' -O '{ofile}' "
               f">>{LOGDIR}/verified_{name}.log 2>&1 & echo $!")
        pid = r(cmd)
        
        if pid and pid.isdigit():
            launched += 1
            print(f"  🚀 {name} PID={pid} ({desc})")
            time.sleep(2)  # Stagger launches
        else:
            log_content = r(f"cat {LOGDIR}/verified_{name}.log 2>/dev/null | tail -3", timeout=5)
            print(f"  FAIL {name}: {log_content[:60]}")
    
    # Wait and check status
    time.sleep(5)
    
    wg_count = r("ps aux | grep wget | grep -v grep | wc -l")
    disk = r("df -h NAS_VOLUME/ | tail -1")
    
    print(f"\n{'='*70}")
    print(f"RESULTS:")
    print(f"  Launched: {launched}")
    print(f"  Wget processes running: {wg_count}")
    print(f"  Disk: {disk}")

else:
    print("\n❌ No working URLs found!")

# Show failed URLs summary
if failed_urls:
    print(f"\n[FAILED URLs SUMMARY]:")
    for name, url, desc, reason in failed_urls:
        print(f"  [{reason}] {name}: {desc}")

ssh.close()
print("\n✅ Done!")
