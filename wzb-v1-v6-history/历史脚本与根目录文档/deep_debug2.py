import paramiko

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

print("=== Deep Debug ===\n")

cmds = [
    ("aria2 out", "cat /tmp/aria2_fixed.out 2>/dev/null"),
    ("aria2 log", "cat /tmp/aria2_fixed.log 2>/dev/null | head -30"),
    ("URL count & sample", "wc -l /tmp/aria2_incomplete_urls.txt; echo '---'; head -5 /tmp/aria2_incomplete_urls.txt; echo '---'; tail -5 /tmp/aria2_incomplete_urls.txt"),
    ("Bad chars in URLs?", "grep -c $'[^\\x20-\\x7E]' /tmp/aria2_incomplete_urls.txt 2>/dev/null || echo 0"),
    ("Test: aria2c with just 5 URLs manually", r'''
export LD_LIBRARY_PATH="NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib:$LD_LIBRARY_PATH"
cd /tmp
echo "https://hf-mirror.com/datasets/google/fleurs/resolve/mainDATA_ROOT/bg_bg/dev.tsv" > /tmp/test5.txt
echo "https://hf-mirror.com/datasets/google/fleurs/resolve/mainDATA_ROOT/bg_bg/test.tsv" >> /tmp/test5.txt
echo "https://hf-mirror.com/datasets/google/fleurs/resolve/mainDATA_ROOT/wo_sn/dev.tsv" >> /tmp/test5.txt
echo "https://hf-mirror.com/datasets/google/fleurs/resolve/mainDATA_ROOT/kn_in/dev.tsv" >> /tmp/test5.txt
echo "https://hf-mirror.com/datasets/google/fleurs/resolve/mainDATA_ROOT/om_et/dev.tsv" >> /tmp/test5.txt

NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c \
    -x 16 -s 16 -j 8 -k 4M -c \
    --check-certificate=false \
    --input-file=/tmp/test5.txt \
    --dir=/tmp/aria2_test5 \
    --console-log-level=notice \
    2>&1 | tail -20

echo "---"
ls -la /tmp/aria2_test5/ 2>/dev/null
'''),
]

for title, cmd in cmds:
    print("--- " + title + " ---")
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=25)
    print(stdout.read().decode()[:1000] or "(empty)")
    print()

ssh.close()
