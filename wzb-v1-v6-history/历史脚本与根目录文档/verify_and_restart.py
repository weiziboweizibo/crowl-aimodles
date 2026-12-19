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

print("=" * 65)
print("URL VERIFICATION -", time.strftime('%H:%M:%S'))
print("=" * 65)

# Test each candidate URL
urls_to_test = [
    # Music - known good sources
    ("OpenSLR-MUSAN", "https://www.openslr.org/resources/17/musan.tar.gz"),
    ("Google-NSynth", "https://download.magenta.tensorflow.org/datasets/nsynth/nsynth-audio.jsonv2.tar.gz"),
    ("Google-MAESTROv3", "https://storage.googleapis.com/magenta-datasets/maestro-v3.0.0.zip"),
    ("Google-MAESTROv2", "https://storage.googleapis.com/magenta-datasets/maestro-v2.0.0-midi.zip"),
    ("GTZAN", "https://storage.googleapis.com/gtzan-dataset/genres/genres.zip"),
    ("AudioSet-balanced", "https://storage.googleapis.com/audioset/audio_balanced_train.tar.gz"),
    
    # TTS/Speech - previously confirmed working
    ("LJSpeech", "https:/DATA_ROOT.keithito.com/LJSpeech-1.1.tar.bz2"),
    ("LibriTTS-clean100", "https://www.openslr.org/resources/121/LibriTTS_rClean-100.tar.gz"),
    ("LibriTTS-clean360", "https://www.openslr.org/resources/121/LibriTTS_rClean-360.tar.gz"),
    ("LibriTTS-500", "https://www.openslr.org/resources/121/LibriTTS_rClean-500.tar.gz"),
    ("LibriTTS-other500", "https://www.openslr.org/resources/121/LibriTTS_rOther-500.tar.gz"),
    ("CMU-ARCTIC", "http://www.festvox.org/cmu_arctic/cmu_us_arctic-0.95-current.tar.bz2"),
    ("CV13-en", "https://voice-prod-datasets-external.s3.amazonaws.com/common-voice/cv-corpus-13.0-2023-03-09-en.tar.gz"),
    ("CV13-zh", "https://voice-prod-datasets-external.s3.amazonaws.com/common-voice/cv-corpus-13.0-2023-03-09-zh-CN.tar.gz"),
    ("TED-LIUM-r3", "https://www.openslr.org/resources/51/TED-LIUM-release3.tar.gz"),
    ("MLS-english", "https://www.openslr.org/resources/94/mls_english.tar.gz"),
    ("MLS-french", "https://www.openslr.org/resources/94/mls_french.tar.gz"),
    ("MLS-spanish", "https://www.openslr.org/resources/94/mls_spanish.tar.gz"),
    ("GlobalPhone-RU", "https://www.openslr.org/resources/89/Russian.tar.gz"),
    
    # Augment
    ("DEMAND-noise", "https://www.cs.columbia.edu/jean/demand/download/Demand16kNoise.tar.gz"),
    ("OpenSLR-RIR", "https://www.openslr.org/resources/28/rir_noises.zip"),
    
    # Code alternatives
    ("Github-CodeSearchNet-py", "https://github.com/github/CodeSearchNet/raw/master/resourcesDATA_ROOT/python.zip"),
]

working_urls = []
failed_urls = []

for name, url in urls_to_test:
    result = r(f"curl -sI --connect-timeout 8 --max-time 15 '{url}' 2>&1 | head -5", timeout=20)
    if "HTTP" in result and ("200" in result or "302" in result):
        size_line = [l for l in result.split('\n') if 'content-length' in l.lower() or 'Content-Length' in l]
        size = size_line[0].split(':')[1].strip() if size_line else "?"
        gb = float(size)/(1024*1024*1024) if size.isdigit() else 0
        status = "✅"
        working_urls.append((name, url, size))
        print(f"  {status} {name:25s} ({size}) {'🔥' if gb>5 else ''}")
    elif "404" in result:
        failed_urls.append((name, url, "404"))
        print(f"  ❌ {name:25s} -> 404 Not Found")
    elif "timed out" in result.lower() or "failed" in result.lower():
        failed_urls.append((name, url, "TIMEOUT"))
        print(f"  ⏱️  {name:25s} -> Timeout")
    else:
        failed_urls.append((name, url, "UNKNOWN"))
        short = result.split('\n')[0] if result else "(empty)"
        print(f"  ❓ {name:25s} -> {short[:60]}")

print(f"\n{'='*65}")
print(f"WORKING: {len(working_urls)} | FAILED: {len(failed_urls)}")

# Now kill all stuck wgets and restart with only working URLs
print(f"\n[RESTARTING WITH VERIFIED URLs...]")
r("pkill -9 wget 2>/dev/null; sleep 1")

BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw"
LOGDIR = "NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs"
launched = 0

for name, url, size in working_urls:
    # Determine target directory based on category
    if any(k in name.lower() for k in ['musan','nsynth','maestro','gtzan','audio']):
        ddir = f"{BASE}/a_music/wget_{name}"
    elif any(k in name.lower() for k in ['libritts','ljspeech','cmu','cv','ted','mls','globalphone']):
        ddir = f"{BASE}/phase_a_audio/wget_{name}"
    elif any(k in name.lower() for k in ['demand','rir']):
        ddir = f"{BASE}/a_augment/wget_{name}"
    elif 'codesearch' in name.lower():
        ddir = f"{BASE}/c_code/wget_{name}"
    else:
        ddir = f"{BASE}/a_music/wget_{name}"
    
    r(f"mkdir -p '{ddir}'")
    
    # Determine output filename
    ofile = None
    for ext in ['.tar.gz','.zip','.bz2']:
        if ext in url.lower():
            ofile = f"{name}{ext}"
            break
    if not ofile:
        ofile = f"{name}.tar.gz"
    
    # Check existing size
    existing = r(f"stat -c%s '{ddir}/{ofile}' 2>/dev/null")
    if existing and int(existing) > 1048576:
        sz_mb = int(existing)/1048576
        print(f"  SKIP {name}: already {sz_mb:.0f}MB")
        continue
    
    # Launch wget
    pid = r(f"cd '{ddir}' && nohup wget --tries=50 --retry-connrefused --waitretry=5 "
           f"--timeout=1800 --continue '{url}' -O '{ofile}' "
           f">>{LOGDIR}/wg_v2_{name}.log 2>&1 & echo $!")
    if pid and pid.isdigit():
        launched += 1
        print(f"  ✅ {name} PID={pid}")

print(f"\nLaunched {launched} verified downloads!")

# Final check after 5 seconds
time.sleep(5)
wg = r("ps aux | grep wget | grep -v grep | wc -l")
disk = r("df -h NAS_VOLUME/ | tail -1")
print(f"\nWget processes: {wg}")
print(f"Disk: {disk}")

ssh.close()
