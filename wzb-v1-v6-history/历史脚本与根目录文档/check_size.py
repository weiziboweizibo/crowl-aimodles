import paramiko

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=60):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

print("=" * 90)
print("🚨 诊断: 文件夹大小从1.1TB→933GB的原因")
print("=" * 90)

out, _ = run(r'''
RAW=NAS_VOLUME/科研素材/v42_infinite_dataset/raw

echo "=== 当前总大小 ==="
du -sh $RAW
echo ""

echo "=== 各子目录大小 (Top 15) ==="
du -sh $RAW/* 2>/dev/null | sort -rh | head -15

echo ""
echo "=== 文件总数 ==="
find $RAW -type f 2>/dev/null | wc -l

echo ""
echo "=== .cache/HF缓存大小 ==="
find $RAW -type d -name ".cache" -exec du -sh {} \; 2>/dev/null | sort -rh | head -5

echo ""
echo "=== 可能的问题目录 (<10 files) ==="
for dir in $RAW/*/; do
    name=$(basename "$dir")
    count=$(find "$dir" -type f 2>/dev/null | wc -l)
    if [ "$count" -lt 10 ]; then
        size=$(du -sh "$dir" 2>/dev/null | awk '{print $1}')
        echo "⚠️  $name: $size ($count files)"
    fi
done
''')
print(out)

client.close()
