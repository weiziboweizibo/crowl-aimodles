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

print("=" * 65)
print("WGET URL TEST -", time.strftime('%H:%M:%S'))
print("=" * 65)

# Test with wget --spider (actually tries to connect properly)
test_urls = [
    ("MUSAN-OpenSLR", "https://www.openslr.org/resources/17/musan.tar.gz"),
    ("LJSpeech", "https:/DATA_ROOT.keithito.com/LJSpeech-1.1.tar.bz2"),
    ("LibriTTS-100", "https://www.openslr.org/resources/121/LibriTTS_rClean-100.tar.gz"),
    ("MAESTRO-v3", "https://storage.googleapis.com/magenta-datasets/maestro-v3.0.0.zip"),
    ("CV13-en", "https://voice-prod-datasets-external.s3.amazonaws.com/common-voice/cv-corpus-13.0-2023-03-09-en.tar.gz"),
]

working = []
for name, url in test_urls:
    # Use wget --spider to test without downloading
    result = r(f"wget --spider --timeout=10 '{url}' 2>&1 | tail -5", timeout=20)
    if "200 OK" in result or "exists" in result.lower():
        # Get size
        size_result = r(f"wget --spider -S '{url}' 2>&1 | grep -i length", timeout=15)
        print(f"  ✅ {name:20s} WORKS! ({size_result[:60]})")
        working.append((name, url))
    elif "404" in result or "Not Found" in result:
        print(f"  ❌ {name:20s} -> 404")
    elif "timed out" in result.lower():
        print(f"  ⏱️  {name:20s} -> Timeout")
    else:
        print(f"  ❓ {name:20s} -> {result[:80]}")

# Also test basic connectivity
print("\n[Basic connectivity tests]:")
tests = [
    ("DNS-google", "nslookup google.com 2>&1 | head -5"),
    ("DNS-openslr", "nslookup www.openslr.org 2>&1 | head -5"),
    ("Ping-8.8.8.8", "ping -c 2 -W 3 8.8.8.8 2>&1 | tail -2"),
    ("Curl-hf-mirror", "curl -sI --connect-timeout 5 https://hf-mirror.com 2>&1 | head -3"),
    ("Curl-github", "curl -sI --connect-timeout 5 https://github.com 2>&1 | head -3"),
]
for tname, tcmd in tests:
    tout = r(tcmd, timeout=15)
    short = tout.replace('\n', ' ')[:80]
    status = "OK" if tout and "ERR" not in tout else "FAIL"
    print(f"  [{status}] {tname}: {short}")

# Check if the existing large files are still growing (previous downloads)
print("\n[Existing large files growth check]:")
# Sample a few known large files
files_to_check = [
    "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/a_a1_zh_dialogue/magicdata_train.tar.gz",
    "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio/libritts_clean360.tar.gz",
    "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/a2_tts_parallel/cn_celeb_v2.tar.gz",
]
for fp in files_to_check:
    sz1 = r(f"stat -c%s '{fp}' 2>/dev/null", timeout=5)
    time.sleep(3)
    sz2 = r(f"stat -c%s '{fp}' 2>/dev/null", timeout=5)
    if sz1 and sz1.isdigit() and sz2 and sz2.isdigit():
        s1, s2 = int(sz1), int(sz2)
        diff = s2 - s1
        gb = s2 / 1073741824
        growing = "📈 GROWING!" if diff > 0 else "⏸️ STATIC"
        print(f"  {fp.split('/')[-1]:30s} {gb:>8.2f}GB {growing} (+{diff/1024:.0f}KB)")
    else:
        print(f"  {fp.split('/')[-1]:30s} NOT FOUND")

# Check current wget processes and what they're doing
print("\n[Current Wget processes]:")
wg_procs = r("ps aux | grep wget | grep -v grep", timeout=10)
if wg_procs:
    for line in wg_procs.split('\n'):
        if line.strip():
            parts = line.split()
            print(f"  PID={parts[1]} {' '.join(parts[14:])[:70]}")
else:
    print("  None")

# Monitor status
mon = r("ps aux | grep auto_monitor_v2 | grep -v grep | wc -l")
print(f"\n[Monitor V2] {'RUNNING' if int(mon)>0 else 'DEAD'}")

disk = r("df -h NAS_VOLUME/ | tail -1")
print(f"[Disk] {disk}")

ssh.close()
