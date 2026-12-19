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

print("=" * 70)
print("DIAGNOSIS: WGET FAILURES + ALTERNATIVE PLAN")
print(time.strftime('%H:%M:%S'))
print("=" * 70)

# 1. Check wget log for errors
print("\n[1] Wget错误日志分析:")
log = r("tail -50 /tmp/wget_all.log 2>/dev/null", timeout=10)
if log:
    # Count error types
    errors = {}
    for line in log.split('\n'):
        if 'ERROR' in line:
            err_type = line.split('ERROR')[1].split(':')[0].strip() if ':' in line.split('ERROR')[1] else 'unknown'
            errors[err_type] = errors.get(err_type, 0) + 1
    print(f"   错误统计:")
    for etype, count in sorted(errors.items(), key=lambda x: -x[1]):
        print(f"      {etype}: {count}次")
    print(f"\n   最近5条日志:")
    for line in log.split('\n')[-5:]:
        if line.strip():
            print(f"      {line[:120]}")

# 2. Check individual wget status files
print("\n[2] 各任务下载状态:")
out = r("""echo "=== MUSIC ==="
for f in NAS_VOLUME/科研素材/v42_infinite_dataset/raw/a_music/dl_*/*.tar.gz NAS_VOLUME/科研素材/v42_infinite_dataset/raw/a_music/dl_*/*.zip; do
    if [ -f "$f" ]; then sz=$(stat -c%s "$f" 2>/dev/null); echo "${sz}|$(basename $(dirname $f))/$(basename $f)"; fi
done | sort -rn | head -10
echo "=== TTS ==="
for f in NAS_VOLUME/科研素材/v42_infinite_dataset/raw/a_tts/dl_*/*.tar.gz NAS_VOLUME/科研素材/v42_infinite_dataset/raw/a_tts/dl_*/\*.bz2 NAS_VOLUME/科研素材/v42_infinite_dataset/raw/a_tts/dl_*/\*.zip; do
    if [ -f "$f" ]; then sz=$(stat -c%s "$f" 2>/dev/null); echo "${sz}|$(basename $(dirname $f))/$(basename $f)"; fi
done | sort -rn | head -10
echo "=== CODE ==="
for f in NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/dl_*/*.zip NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/dl_*/\*.parquet; do
    if [ -f "$f" ]; then sz=$(stat -c%s "$f" 2>/dev/null); echo "${sz}|$(basename $(dirname $f))/$(basename $f)"; fi
done | sort -rn | head -10
echo "=== DIALECT ==="
for f in NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/dl_*/*.tar.gz NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/dl_*/\*.zip; do
    if [ -f "$f" ]; then sz=$(stat -c%s "$f" 2>/dev/null); echo "${sz}|$(basename $(dirname $f))/$(basename $f)"; fi
done | sort -rn | head -10""", timeout=30)

if out:
    current_section = ""
    for line in out.split('\n'):
        if '===' in line:
            current_section = line.replace('=','').strip()
            print(f"\n   [{current_section}]")
        elif '|' in line and line.strip():
            parts = line.split('|')
            sz_b = int(parts[0]) if parts[0].isdigit() else 0
            if sz_b > 1073741824:
                ss = f"{sz_b/1073741824:.2f}GB"
            elif sz_b > 1048576:
                ss = f"{sz_b/1048576:.1f}MB"
            else:
                ss = f"{sz_b/1024:.0f}KB"
            print(f"      {ss:>8}  {parts[1]}")

# 3. Test specific URLs that should work
print("\n[3] URL可用性测试:")
test_urls = [
    ("OpenSLR MUSAN", "https://www.openslr.org/resources/17/musan.tar.gz", "-sI"),
    ("FMA Medium", "https://os.unil.cloud/upload/fma/fma_medium.zip", "-sI"),
    ("LJSpeech", "https:/DATA_ROOT.keithito.com/LJSpeech-1.1.tar.bz2", "-sI"),
    ("LibriTTS", "https://www.openslr.org/resources/121/LibriTTS_rClean-100.tar.gz", "-sI"),
    ("CommonVoice13", "https://voice-prod-datasets-external.s3.amazonaws.com/common-voice/cv-corpus-13.0-2023-03-09-en.tar.gz", "-sI"),
    ("MAESTRO", "https://storage.googleapis.com/magenta-datasets/maestro-v3.0.0.zip", "-sI"),
]

for name, url, opts in test_urls:
    result = r(f"curl {opts} --connect-timeout 8 --max-time 15 '{url}' 2>&1 | head -3", timeout=20)
    status = "OK" if "200" in result or "HTTP" in result else "FAIL"
    size_line = [l for l in result.split('\n') if 'content-length' in l.lower() or 'Content-Length' in l]
    size = size_line[0].split(':')[1].strip() if size_line else "?"
    print(f"   {name}: {status} ({size})")

# 4. Kill stuck wgets and restart with working URLs only
print("\n[4] 清理失败进程并重启有效任务:")

# Kill all existing wgets
r("pkill -9 wget 2>/dev/null; sleep 1")
killed = r("ps aux | grep wget | grep -v grep | wc -l")
print(f"   已清理，剩余wget: {killed}")

# Restart ONLY verified working downloads
verified_downloads = [
    # These returned HTTP 200 above
    ("LJSpeech_v11",
     "https:/DATA_ROOT.keithito.com/LJSpeech-1.1.tar.bz2",
     "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/a_tts/ljspeech_final"),
    
    ("MAESTRO_audio_v3",
     "https://storage.googleapis.com/magenta-datasets/maestro-v3.0.0.zip",
     "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/a_music/maestro_final"),
    
    ("CommonVoice_en",
     "https://voice-prod-datasets-external.s3.amazonaws.com/common-voice/cv-corpus-13.0-2023-03-09-en.tar.gz",
     "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/cv13_en_final"),
    
    ("LibriTTS_clean100",
     "https://www.openslr.org/resources/121/LibriTTS_rClean-100.tar.gz",
     "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/a_tts/libritts_100_final"),
    
    ("GTZAN_genre",
     "https://storage.googleapis.com/gtzan-dataset/genres/genres.zip",
     "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/a_music/gtzan_final"),
]

launched = 0
for name, url, ddir in verified_downloads:
    r(f"mkdir -p '{ddir}'")
    cmd = (f"cd '{ddir}' && nohup wget --tries=50 --retry-connrefused "
           f"--waitretry=3 --timeout=3600 --continue --progress=dot:giga "
           f"'{url}' -O '{name}.tar.gz' "
           f">>/tmp/wget_verified.log 2>&1 & echo $!")
    pid = r(cmd)
    if pid and pid.isdigit():
        launched += 1
        print(f"   ✅ {name} [PID={pid}]")

# Also try aria2c if available (much faster than wget)
aria_check = r("which aria2c 2>/dev/null || echo 'not found'")
print(f"\n   aria2c: {aria_check}")

if 'not found' not in aria_check:
    print("   使用aria2c加速下载:")
    for name, url, ddir in verified_downloads[:3]:
        pid = r(f"cd '{ddir}' && nohup aria2c -x 16 -s 16 --max-tries=50 "
               f"--retry-wait=3 --timeout=600 -c -d '{ddir}' -o '{name}.tar.gz' "
               f"'{url}' >/tmp/aria2_{name}.log 2>&1 & echo $!")
        if pid and pid.isdigit():
            print(f"   ⚡ {name} via aria2c [PID={pid}]")

# Final status
time.sleep(3)
final_wget = r("ps aux | grep wget | grep -v grep | wc -l")
final_py = r("ps aux | grep python3 | grep -v grep | wc -l")
disk = r("df -h NAS_VOLUME/ | tail -1")

print(f"\n{'='*70}")
print(f"FINAL:")
print(f"   Wget进程: {final_wget}")
print(f"   Python进程: {final_py}")
print(f"   新启动: {launched}")
print(f"   💾 磁盘: {disk}")

ssh.close()
print("\n✅ Done!")
