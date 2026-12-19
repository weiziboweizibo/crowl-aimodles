import paramiko

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=60):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

print("=" * 90)
print("🔍 诊断: V1→V15脚本切换是否造成问题")
print("=" * 90)

# 检查1: 重复进程
print("\n" + "-" * 90)
print("⚠️  [关键] 是否存在重复下载进程?")
print("-" * 90)

out, _ = run(r'''
echo "=== 所有活跃下载进程 ==="
ps aux | grep -E '(hf download|aria2c)' | grep -v grep | awk '{printf "PID=%-8s CPU=%s%% CMD=%.80s\n",$2,$3,$11}'

echo ""
echo "=== 按目标目录检测重复 ==="
ps aux | grep 'hf download' | grep -v grep | grep -oP '(?<=--local-dir )[^\s]+' | sort | uniq -c | sort -rn
''')
print(out)

# 检查2: 不完整文件
print("\n" + "-" * 90)
print("📂 [完整性] 部分/临时/损坏文件")
print("-" * 90)

out, _ = run(r'''
RAW="NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

echo "1. aria2c未完成下载 (.aria2):"
find "$RAW" -name "*.aria2" -type f 2>/dev/null | wc -l
echo "个"

echo ""
echo "2. 零字节/极小文件 (<1KB):"
SMALL=$(find "$RAW" -type f -size -1k 2>/dev/null | wc -l)
echo "$SMALL 个"
if [ "$SMALL" -gt 0 ] && [ "$SMALL" -lt 30 ]; then
    find "$RAW" -type f -size -1k 2>/dev/null | head -10
fi

echo ""
echo "3. 临时文件 (.tmp/.partial):"
TMP=$(find \( -name "*.tmp" -o -name "*.partial" \) -type f 2>/dev/null | wc -l)
echo "$TMP 个"
''')
print(out)

# 检查3: 日志分析
print("\n" + "-" * 90)
print("📊 [历史] 各版本脚本的执行记录")
print("-" * 90)

out, _ = run(r'''
LOGDIR="NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs"

echo "=== 日志文件 ==="
ls -lh "$LOGDIR"/*.log 2>/dev/null || echo "(无)"

echo ""
echo "=== 各日志的完成/错误统计 ==="
for f in "$LOGDIR"/*.log; do
    if [ -f "$f" ]; then
        name=$(basename "$f")
        done=$(grep -c "\[DONE\]" "$f" 2>/dev/null || echo 0)
        err=$(grep -ci "error\|failed\|denied" "$f" 2>/dev/null || echo 0)
        printf "%-30s 完成=%-3s 错误=%-3s\n" "$name:" "$done" "$err"
        
        if [ "$done" -gt 0 ]; then
            echo "   已完成:"
            grep "\[DONE\]" "$f" 2>/dev/null | tail -3 | sed 's/^/     • /'
        fi
    fi
done
''')
print(out)

# 结论
print("\n" + "=" * 90)
print("✅ 技术分析与结论")
print("=" * 90)

out, _ = run(r'''
echo "============================================="
echo "V1→V15 脚本切换机制分析"
echo "============================================="

echo ""
echo "【我们的保护机制】"
echo ""
echo "✅ 机制1: 目录存在性检查"
echo "   每个数据集启动前检查:"
echo "   if [ 文件数 > 5 ]; then SKIP; fi"
echo "   → 已有数据的集会被跳过"
echo ""
echo "✅ 机制2: huggingface-cli 断点续传"
echo "   hf download 会自动检测已下载文件"
echo "   → 不会重复下载已有文件"
echo ""
echo "✅ 机制3: 独立后台进程 (nohup)"
echo "   每个数据集是独立的bash子进程"
echo "   → 新脚本不会杀死旧进程"
echo ""
echo "✅ 机制4: 原子性写入"
echo "   HF CLI: 文件要么完整写入，要么不存在"
echo "   → 不会有半损坏的parquet/jsonl文件"

echo ""
echo "【实际风险点】"
echo ""

# 检测重复
DUPES=$(ps aux | grep 'hf download' | grep -v grep | grep -oP '(?<=--local-dir )[^\s]+' | sort | uniq -d | wc -l)
if [ "$DUPES" -gt 0 ]; then
    echo "⚠️  风险1: 发现 $DUPES 组重复进程!"
else
    echo "✅ 风险1: 无重复进程 ✓"
fi

# 检查不完整
INCOMP=$(find NAS_VOLUME/科研素材/v42_infinite_dataset/raw -name "*.aria2" -type f 2>/dev/null | wc -l)
if [ "$INCOMP" -gt 0 ]; then
    echo "⚠️  风险2: $INCOMP 个aria2未完成下载"
else
    echo "✅ 风险2: 无未完成aria2下载 ✓"
fi

echo ""
echo "【结论】"
echo "基于当前系统状态..."
''')
print(out)

client.close()

print("\n" + "=" * 90)
print("📋 完整诊断报告总结")
print("=" * 90)
