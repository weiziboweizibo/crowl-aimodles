import paramiko
import time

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

print("=" * 65)
print("CHECK NEW DOWNLOADS + SEARCH MORE SOURCES")
print(time.strftime('%H:%M:%S'))
print("=" * 65)

# Check if MAESTRO and ESC-50 are actually downloading
print("\n[1] 检查新下载状态:")
for name, fname in [("maestro_v3", "maestro-v3.0.0.zip"), ("esc50_github", "esc50-master.zip")]:
    fpath = f"{BASE}/a_music/{fname}"
    sz1 = r(f"stat -c%s '{fpath}' 2>/dev/null", timeout=5)
    time.sleep(5)
    sz2 = r(f"stat -c%s '{fpath}' 2>/dev/null", timeout=5)
    
    if sz1 and sz1.isdigit() and sz2 and sz2.isdigit():
        s1, s2 = int(sz1), int(sz2)
        diff = s2 - s1
        gb = s2 / 1073741824
        
        if s2 > 0:
            growing = "📈 GROWING!" if diff > 0 else "⏸️ STUCK"
            speed = f"+{diff/1024:.0f}KB/s" if diff > 0 else ""
            print(f"  ✅ {name}: {gb:.2f}GB {growing} {speed}")
        else:
            print(f"  ❌ {name}: file exists but 0 bytes")
    elif sz1 and sz1.isdigit() and int(sz1) > 0:
        print(f"  📥 {name}: {int(sz1)/1048576:.1f}MB (checking growth...)")
    else:
        log = r(f"tail -5 {LOGDIR}/verified_{name}.log 2>/dev/null", timeout=5)
        print(f"  ❓ {name}: {log[:100] if log else 'no file/log'}")

# Check wget processes
wg = r("ps aux | grep wget | grep -v grep", timeout=10)
if wg:
    print("\n[2] Wget进程:")
    for line in wg.split('\n'):
        if line.strip():
            parts = line.split()
            url_part = ' '.join(parts[15:]) if len(parts) > 15 else ''
            if len(url_part) > 60: url_part = url_part[:60] + "..."
            print(f"   PID={parts[1]} {url_part}")

# Try NSynth with longer timeout (previous test showed "Connecting...")
print("\n[3] 重试NSynth(延长超时):")
nsynth_test = r("wget --timeout=30 --tries=1 'https://download.magenta.tensorflow.org/datasets/nsynth/nsynth-audio.jsonv2.tar.gz' -O /tmp/nsynth_test.tar.gz 2>&1 | tail -5", timeout=40)
print(f"   NSynth audio: {nsynth_test[:150]}")

nsynth_sz = r("stat -c%s /tmp/nsynth_test.tar.gz 2>/dev/null", timeout=5)
if nsynth_sz and int(nsynth_sz) > 0:
    print(f"   Downloaded: {int(nsynth_sz)/1048576:.1f}MB!")
    # If it works, move to proper location and continue in background
    r(f"mv /tmp/nsynth_test.tar.gz '{BASE}/a_music/' && cd '{BASE}/a_music' && nohup wget --tries=50 --timeout=3600 --continue "
       f"'https://download.magenta.tensorflow.org/datasets/nsynth/nsynth-audio.jsonv2.tar.gz' -O nsynth-audio.jsonv2.tar.gz "
       f">>{LOGDIR}/nsynth_audio.log 2>&1 &")
    print(f"   → Launched background NSynth download!")

# Try more Google Storage URLs that might work
print("\n[4] 测试更多Google Storage数据集:")
gs_tests = [
    ("AudioSet_unbal", "https://storage.googleapis.com/audioset/audio_unbal_train.tar.gz"),
    ("SpeechCommands", "https://storage.googleapis.com/datasets/speech_commands_v0.02.tar.gz"),
    ("VoxCeleb2", "https://www.robots.ox.ac.uk/~vggDATA_ROOT/voxceleb/voxceleb2_dev.tar.gz"),
]

for gname, gurl in gs_tests:
    gt = r(f"wget --spider --timeout=12 '{gurl}' 2>&1 | tail -2", timeout=18)
    if "200 OK" in gt:
        print(f"  ✅ {gname}")
        r(f"cd '{BASE}/a_music' && nohup wget --tries=50 --timeout=3600 --continue '{gurl}' -O '{gname}.tar.gz' >>{LOGDIR}/{gname}.log 2>&1 &")
    elif "404" in gt or "does not exist" in gt:
        print(f"  ❌ {gname}: 404")
    elif "timed out" in gt.lower():
        print(f"  ⏱️  {gname}: Timeout (may still work)")
        # Launch anyway - might be slow but reachable
        r(f"cd '{BASE}/a_music' && nohup wget --tries=100 --timeout=7200 --continue '{gurl}' -O '{gname}.tar.gz' >>{LOGDIR}/{gname}.log 2>&1 &")
        print(f"     → Launched anyway (long timeout)")
    else:
        print(f"  ❓ {gname}: {gt[:60]}")

# Try HuggingFace direct download for code datasets (using different approach)
print("\n[5] 尝试HuggingFace直接文件下载(绕过LFS):")

hf_direct = [
    ("starcoderdata_py_parquet", "https://huggingface.co/datasets/bigcode/starcoderdata/resolve/mainDATA_ROOT/python/train/*.parquet?download=true"),
]

# Actually try a different approach - use huggingface_hub with token or streaming
# For now, let's try the HuggingFace CDN directly for specific files
hf_cdn_tests = [
    ("codeparrot_clean", "https://huggingface.co/datasets/codeparrot/codeparrot-clean/resolve/main/train/python.parquet?download=true"),
    ("alpaca_cleaned", "https://huggingface.co/datasets/tatsu-lab/alpaca_cleaned/resolve/main/alpaca_data_cleaned.json?download=true"),
    ("dolly_15k", "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl?download=true"),
]

for hname, hurl in hf_cdn_tests:
    ht = r(f"wget --spider --timeout=15 '{hurl}' 2>&1 | tail -3", timeout=20)
    if "200 OK" in ht or "OK" in ht:
        print(f"  ✅ {hname}")
        target_dir = f"{BASE}/c_code" if "codeparrot" in hname else f"{BASE}/a_dialogue"
        r(f"mkdir -p '{target_dir}' && cd '{target_dir}' && nohup wget --tries=30 --timeout=1800 --continue '{hurl}' -O '{hname}.parquet' >>{LOGDIR}/hf_{hname}.log 2>&1 &")
    elif "404" in ht or "error" in ht.lower():
        print(f"  ❌ {hname}: {ht[:80]}")
    else:
        print(f"  ❓ {hname}: {ht[:80]}")

# Final summary
time.sleep(3)
wg_final = r("ps aux | grep wget | grep -v grep | wc -l")
disk = r("df -h NAS_VOLUME/ | tail -1")

print(f"\n{'='*65}")
print(f"FINAL STATUS:")
print(f"  Wget processes: {wg_final}")
print(f"  Disk: {disk}")

s1 = r("cat /proc/net/dev | head -3 | tail -1")
time.sleep(3)
s2 = r("cat /proc/net/dev | head -3 | tail -1")
try:
    p1,p2=s1.split(),s2.split()
    sp=(int(p2[1])-int(p1[1]))//3
    if sp>1048576: print(f"  Speed: ⬇️ {sp/1048576:.1f} MB/s")
    elif sp>1024: print(f"  Speed: ⬇️ {sp/1024:.1f} KB/s")
except: pass

ssh.close()
