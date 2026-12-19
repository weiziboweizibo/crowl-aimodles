import paramiko

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=30):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

print("=" * 90)
print("🚨 紧急诊断: 为什么总大小从1.1TB降到933GB?")
print("=" * 90)

# 1. 详细对比各子目录大小
out, _ = run(r'''
RAW="NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

echo "=== 当前总大小 ==="
du -sh "$RAW"
echo ""

echo "=== 各子目录详细对比 (按大小排序) ==="
du -sh "$RAW"/* 2>/dev/null | sort -rh | head -20

echo ""
echo "=== 关键数据集变化检测 ==="

# Phase-A
echo "[Phase-A] 音频:"
du -sh "$RAW/a_a1_zh_dialogue" "$RAW/a2_tts_parallel" "$RAW/a_a1_multi_dialogue" \
      "$RAW/a_a1_en_dialogue" "$RAW/phase_a_audio" "$RAW/a3_music_env" 2>/dev/null

echo ""
echo "[Phase-B] 文本:"
du -sh "$RAW/b_text/c4" "$RAW/b_text/wikipedia" "$RAW/phase_b_text" \
      "$RAW/b_text/hplt_3.0"* "$RAW/b_text/wikitext103"* 2>/dev/null | sort -rh

echo ""
echo "[Phase-C] 代码:"
du -sh "$RAW/c_code" "$RAW/c_code/the_stack"* "$RAW/phase_c_code" 2>/dev/null | sort -rh

echo ""
echo "[Phase-D] 方言:"
du -sh "$RAW/d_dialects/fleurs" "$RAW/d_dialects/commonvoice"* "$RAW/phase_d_dialect" 2>/dev/null | sort -rh
''')
print(out)

# 2. 检查是否有文件被删除或清理
print("\n" + "-" * 90)
print("🔍 [检查] 文件数量和缓存清理")
print("-" * 90)

out, _ = run(r''
RAW="NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

echo "=== 总文件数统计 ==="
TOTAL_FILES=$(find "$RAW" -type f 2>/dev/null | wc -l)
echo "当前文件总数: $TOTAL_FILES"

echo ""
echo "=== .cache 目录 (HF缓存) 大小 ==="
CACHE_SIZE=$(find "$RAW" -type d -name ".cache" -exec du -sh {} \; 2>/dev/null | awk '{sum+=$1} END {print sum}')
find "$RAW" -type d -name ".cache" -exec du -sh {} \; 2>/dev/null | sort -rh | head -10

echo ""
echo "=== 最近修改的文件 (可能被删除/替换) ==="
find "$RAW" -type f -mmin -60 2>/dev/null | head -20 | while read f; do
    size=$(stat -c%s "$f" 2>/dev/null)
    if [ -n "$size" ] && [ "$size" -gt 0 ]; then
        mb=$((size / 1048576))
        printf "  %8d MB  %s\n" "$mb" "$f"
    fi
done | sort -rn | head -10

echo ""
echo "=== 空目录或极小目录 (可能数据丢失) ==="
for dir in "$RAW"/*/; do
    name=$(basename "$dir")
    files=$(find "$dir" -type f 2>/dev/null | wc -l)
    size=$(du -sh "$dir" 2>/dev/null | awk '{print $1}')
    
    if [ "$files" -lt 5 ]; then
        echo "  ⚠️  $name: $size ($files files) ← 可能有问题!"
    fi
done
''')
print(out)

# 3. 检查日志看是否有删除操作
print("\n" + "-" * 90)
print("📜 [日志] 近期是否有清理操作")
print("-" * 90)

out, _ = run(r''
LOGS="NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs"

echo "=== 最近修改的日志文件 ==="
ls -lt "$LOGS"/*.log 2>/dev/null | head -10 | awk '{print $6, $7, $9}'

echo ""
echo "=== speed_boost.log 最后20行 (aria2c启动记录) ==="
tail -20 "$LOGS/speed_boost.log" 2>/dev/null || echo "(不存在)"

echo ""
echo "=== aria2c_ultimate.log 最后10行 ==="
tail -10 "$LOGS/aria2c_ultimate.log" 2>/dev/null || echo "(不存在)"
''')
print(out)

client.close()
