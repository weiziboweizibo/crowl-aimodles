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
print("DEEP NETWORK DIAGNOSTICS -", time.strftime('%H:%M:%S'))
print("=" * 65)

# 1. Wget version and SSL info
print("\n[1] Wget/SSL info:")
print(f"   Version: {r('wget --version | head -1')}")
print(f"   SSL: {r('wget --version | grep -i ssl')}")
print(f"   OpenSSL: {r('openssl version 2>/dev/null')}")
print(f"   Python ssl: {r('python3 -c \"import ssl; print(ssl.OPENSSL_VERSION)\" 2>/dev/null')}")

# 2. Test actual download attempt (not just spider)
print("\n[2] Actual download test (first 5KB):")
test_url = "https://www.openslr.org/resources/121/LibriTTS_rClean-100.tar.gz"
r(f"mkdir -p /tmp/dl_test")
result = r(f"cd /tmp/dl_test && wget --timeout=15 --tries=1 '{test_url}' -O test_file.tar.gz 2>&1", timeout=25)
print(f"   LibriTTS: {result[:200]}")

# Also test with verbose
print("\n[3] Verbose connection test:")
verb_result = r(f"wget --timeout=10 --spider -d 'https://www.openslr.org/resources/121/' 2>&1 | tail -20", timeout=20)
print(f"   {verb_result[:300]}")

# 4. Compare working vs non-working
print("\n[4] Compare MUSAN(works) vs LibriTTS(404):")
musan_detail = r("wget --timeout=10 --spider -S 'https://www.openslr.org/resources/17/musan.tar.gz' 2>&1 | grep -E '(HTTP|Location|Content|error)'", timeout=15)
libri_detail = r("wget --timeout=10 --spider -S 'https://www.openslr.org/resources/121/LibriTTS_rClean-100.tar.gz' 2>&1 | grep -E '(HTTP|Location|Content|error)'", timeout=15)
print(f"   MUSAN: {musan_detail}")
print(f"   LibriTTS: {libri_detail}")

# 5. Try HTTP (non-HTTPS) 
print("\n[5] HTTP vs HTTPS test:")
http_test = r("wget --timeout=10 --spider 'http://www.openslr.org/resources/17/musan.tar.gz' 2>&1 | tail -3", timeout=15)
https_test = r("wget --timeout=10 --spider 'https://www.openslr.org/resources/17/musan.tar.gz' 2>&1 | tail -3", timeout=15)
print(f"   HTTP:  {http_test}")
print(f"   HTTPS: {https_test}")

# 6. Check if it's a specific resource issue
print("\n[6] OpenSLR directory listing test:")
dir_17 = r("wget --timeout=10 --spider -S 'https://www.openslr.org/resources/17/' 2>&1 | tail -5", timeout=15)
dir_121 = r("wget --timeout=10 --spider -S 'https://www.openslr.org/resources/121/' 2>&1 | tail -5", timeout=15)
print(f"   /resources/17/:  {dir_17}")
print(f"   /resources/121/: {dir_121}")

# 7. Curl detailed test
print("\n[7] Curl detailed comparison:")
for url in [
    "https://www.openslr.org/resources/17/musan.tar.gz",
    "https://www.openslr.org/resources/121/LibriTTS_rClean-100.tar.gz",
]:
    cr = r(f"curl -vL --connect-timeout 10 --max-time 15 '{url}' 2>&1 | grep -E '(HTTP|< |> )' | head -10", timeout=20)
    name = url.split('/')[-1]
    print(f"   {name}: {cr[:150]}")

# 8. Check existing successful downloads - how did they get there?
print("\n[8] Previously downloaded large files analysis:")
big_files = r("""find NAS_VOLUME/科研素材/v42_infinite_dataset/raw -type f -size +1G 2>/dev/null | while read f; do
sz=$(stat -c%s "$f"); fn=$(basename "$f"); pd=$(dirname "$f"|sed 's|.*/raw/||'); echo "${sz}|${pd}/${fn}"
done | sort -rn | head -15""", timeout=30)
if big_files:
    total_gb = 0
    for line in big_files.split('\n'):
        if '|' in line:
            s,f=line.split('|',1)
            sb=int(s) if s.isdigit() else 0
            total_gb += sb/1073741824
            ss=f"{sb/1073741824:.1f}GB" if sb>1073741824 else f"{sb/1048576:.0f}MB"
            print(f"   {ss:>7}  {f}")
    print(f"\n   Total in large files: {total_gb:.1f} GB")

# 9. Check what's actually in phase_a_audio (273GB!)
print("\n[9] phase_a_audio contents (top 15 by size):")
contents = r(f"ls -lhS NAS_VOLUME/科研素材/v42_infinite_dataset/raw/phase_a_audio/ 2>/dev/null | head -18", timeout=15)
if contents:
    for line in contents.split('\n'):
        print(f"   {line}")

# 10. Final summary
disk = r("df -h NAS_VOLUME/ | tail -1")
wg = r("ps aux | grep wget | grep -v grep | wc -l")
py = r("ps aux | grep python3 | grep -v grep | wc -l")
mon = r("ps aux | grep auto_monitor_v2 | grep -v grep | wc -l")
print(f"\n[SUMMARY]")
print(f"   Disk: {disk}")
print(f"   Processes: Wget={wg}, Python={py}, Monitor={mon}")

ssh.close()
