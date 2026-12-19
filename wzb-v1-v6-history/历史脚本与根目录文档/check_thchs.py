import paramiko
import base64

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

def run(cmd, t=60):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

check = '''
SD=$(find NAS_VOLUME -name "00_setup_nas.sh" -type f 2>/dev/null | head -1 | xargs dirname 2>/dev/null)
DD=$(dirname "$SD")
RAW="$DD/raw"
LOGS="$DD/logs"

echo "========== THCHS-30 下载状态检测 =========="
echo ""

echo "[1] THCHS-30 文件是否存在:"
find "$RAW" -name "*thchs*" -o -name "*THCHS*" 2>/dev/null | while IFS= read -r f; do
    sz=$(stat -c%s "$f" 2>/dev/null || echo 0)
    printf "  %s  (%d MB)\n" "$f" $((sz/1048576))
done
if [ $(find "$RAW" -name "*thchs*" 2>/dev/null | wc -l) -eq 0 ]; then
    echo "  (未找到任何thchs文件)"
fi

echo ""
echo "[2] 日志中THCHS相关记录:"
grep -i "thchs\|SLR18\|18/data_thchs" "$LOGS/download_2tb.log" 2>/dev/null || echo "  (无记录)"

echo ""
echo "[3] 日志中所有OK/FAIL记录 (含大小):"
grep -E "<< OK|<< FAIL" "$LOGS/download_2tb.log" 2>/dev/null | tail -25 || echo "  (无)"

echo ""
echo "[4] 当前活跃下载进程 (找thchs):"
ps aux | grep -i thchs | grep -v grep || echo "  (无thchs进程)"

echo ""
echo "[5] 03_speech_chinese 目录内容:"
ls -lah "$RAW/03_speech_chinese/" 2>/dev/null || echo "  (目录不存在或为空)"
echo ""
du -sh "$RAW/03_speech_chinese/" 2>/dev/null || echo "  0"

echo ""
echo "[6] 所有curl/wget进程及目标URL:"
ps aux | grep -E "(curl|wget)" | grep -v grep | while read line; do
    url=$(echo "$line" | grep -oE 'https?://[^ ]+' | head -1)
    fname=$(echo "$line" | grep -oE '-o [^ ]+' | sed 's/-o //')
    printf "  %s\n  -> %s\n\n" "$fname" "$url"
done
'''

b64 = base64.b64encode(check.encode('utf-8')).decode('ascii')
out, err = run(f'echo "{b64}" | base64 -d | bash', 90)
print(out)
if err:
    print('STDERR:', err[:300])

client.close()