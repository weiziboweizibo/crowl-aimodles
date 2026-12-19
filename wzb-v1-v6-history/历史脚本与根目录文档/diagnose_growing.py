import paramiko, time

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=60):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

out, err = run(r'''
echo "=== Which files are ACTUALLY growing? (sample before/after 20 sec) ==="

# Snapshot 1: all file sizes
> /tmp/before.txt
find NAS_VOLUME/科研素材/v42_infinite_dataset/raw -type f \( -name "*.tar.gz" -o -name "*.tgz" -o -name "*.bz2" -o -name "*.zip" -o -name "*.parquet" \) 2>/dev/null | while IFS= read -r f; do
    sz=$(stat -c%s "$f" 2>/dev/null || echo 0)
    echo "$sz $f" >> /tmp/before.txt
done

sleep 20

# Snapshot 2: compare
echo "GROWING FILES (sorted by growth desc):"
echo "----------------------------------------"
while read line; do
    sz1=$(echo "$line" | awk '{print $1}')
    f=$(echo "$line" | awk '{$1=""; print $0}' | sed 's/^ //')
    if [ -f "$f" ]; then
        sz2=$(stat -c%s "$f" 2>/dev/null || echo 0)
        diff=$((sz2-sz1))
        if [ $diff -gt 524288 ]; then  # >512KB growth
            printf "%10d KB/s  %10d MB  %s\n" $((diff/1024/20)) $((sz2/1048576)) "$(basename "$f")"
        fi
    fi
done < /tmp/before.txt | sort -rn

rm -f /tmp/before.txt

echo ""
echo "=== Stalled files (>100MB but NO growth in 20sec) ==="
echo "(these are wasting process slots!)"
STALLED_COUNT=0
while read line; do
    sz1=$(echo "$line" | awk '{print $1}')
    f=$(echo "$line" | awk '{$1=""; print $0}' | sed 's/^ //')
    if [ -f "$f" ]; then
        sz2=$(stat -c%s "$f" 2>/dev/null || echo 0)
        diff=$((sz2-sz1))
        if [ $sz1 -gt 104857600 ] && [ $diff -eq 0 ] && [ -f "$f.aria2" ]; then
            printf "%10d MB  [STALLED]  %s\n" $((sz1/1048576)) "$(basename "$f")"
            STALLED_COUNT=$((STALLED_COUNT+1))
        fi
    fi
done < /tmp/before_stalled.txt 2>/dev/null
echo "Total stalled: $STALLED_COUNT"

echo ""
echo "=== Server response test ==="
echo "--- Test OpenSLR main site ---"
curl -k -s -o /dev/null -w "HTTP=%{http_code} Speed=%{speed_download}B/s Time=%{time_total}s\n" \
    --max-time 10 --range 0-10485759 "https://openslr.org/resources/68/train_set.tar.gz" 2>&1
echo ""
echo "--- Test hf-mirror.com ---"
curl -s -o /dev/null -w "HTTP=%{http_code} Speed=%{speed_download}B/s Time=%{time_total}s\n" \
    --max-time 10 --range 0-10485759 "https://hf-mirror.com/datasets/k2-fsa/LibriSpeech/resolve/main/train-clean-100.tar.gz" 2>&1
echo ""
echo "--- Test Wikipedia ---"
curl -s -o /dev/null -w "HTTP=%{http_code} Speed=%{speed_download}B/s Time=%{time_total}s Size=%{size_download}\n" \
    --max-time 10 --range 0-10485759 "https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles.xml.bz2" 2>&1
''')
print(out)
client.close()
