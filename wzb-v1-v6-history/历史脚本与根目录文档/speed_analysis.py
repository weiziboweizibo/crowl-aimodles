import paramiko, time

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=60):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

print("=" * 90)
print("🚀 速度优化: 分析当前瓶颈 + 提升方案")
print("=" * 90)

# 1. 当前状态分析
print("\n" + "-" * 90)
print("📊 [1] 当前下载状态深度分析")
print("-" * 90)

out, _ = run(r'''
RAW="NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

echo "=== 磁盘写入速度 (10秒采样) ==="
SIZE1=$(find "$RAW" -type f -exec stat -c%s {} \; 2>/dev/null | awk '{s+=$1} END {printf "%.0f", s}')
sleep 10
SIZE2=$(find "$RAW" -type f -exec stat -c%s {} \; 2>/dev/null | awk '{s+=$1} END {printf "%.0f", s}')

DIFF=$((SIZE2 - SIZE1))
DISK_MBPS=$((DIFF / 10 / 1048576))
echo "磁盘写入: ~${DISK_MBPS} MB/s (10秒平均)"

echo ""
echo "=== 活跃进程详情 ==="
echo "HF Download 进程:"
ps aux | grep 'hf download' | grep -v grep | while read line; do
    pid=$(echo $line | awk '{print $2}')
    cpu=$(echo $line | awk '{print $3}')
    mem=$(echo $line | awk '{print $4}')
    
    # 获取目标目录和repo
    cmd_info=$(cat /proc/$pid/cmdline 2>/dev/null | tr '\0' ' ' | grep -oP '(?<=download )\S+' | head -1)
    
    printf "  PID=%-8s CPU=%-5s%% MEM=%-5s%% Repo=%s\n" "$pid" "$cpu" "$mem" "${cmd_info:-unknown}"
done

echo ""
echo "aria2c 进程:"
ps aux | grep aria2c | grep -v grep | while read line; do
    pid=$(echo $line | awk '{print $2}')
    cpu=$(echo $line | awk '{print $3}')
    printf "  PID=%-8s CPU=%-5s%% (aria2c多线程)\n" "$pid" "$cpu"
done

echo ""
echo "=== 各数据集实时增长速率 ==="
# 监控主要数据集的增长
MONITOR_DIRS=(
    "$RAW/b_text/c4:C4"
    "$RAW/d_dialects/fleurs:FLEURS"
    "$RAW/a_a1_zh_dialogue:中文对话"
    "$RAW/c_code/refinecode_fix:RefineCode"
)

for entry in "${MONITOR_DIRS[@]}"; do
    dir="${entry%%:*}"
    name="${entry##*:}"
    
    if [ -d "$dir" ]; then
        size1=$(du -sb "$dir" 2>/dev/null | awk '{print $1}')
        sleep 3
        size2=$(du -sb "$dir" 2>/dev/null | awk '{print $1}')
        
        if [ -n "$size1" ] && [ -n "$size2" ] && [ "$size1" != "$size2" ]; then
            diff=$(( (size2 - size1) / 3 / 1048576 ))
            total_size=$(du -sh "$dir" 2>/dev/null | awk '{print $1}')
            printf "  %-20s %8s (+%d MB/s 活跃!)\n" "$name:" "$total_size" "$diff"
        else
            total_size=$(du -sh "$dir" 2>/dev/null | awk '{print $1}')
            printf "  %-20s %8s (静止)\n" "$name:" "$total_size"
        fi
    fi
done
''')
print(out)

# 2. 瓶颈分析
print("\n" + "-" * 90)
print("🔍 [2] 瓶颈识别")
print("-" * 90)

out, _ = run(r'''
echo "=== 网络带宽测试 ==="
# 测试到不同源的速度

echo ""
echo "[测试1] hf-mirror.com 响应时间:"
time curl -s -o /dev/null -w "HTTP %{http_code} | 时间: %{time_total}s | 速度: %{speed_download} bytes/s\n" \
    "https://hf-mirror.com" 2>&1 | tail -1

echo ""
echo "[测试2] huggingface.co 直连:"
timeout 5 curl -s -o /dev/null -w "HTTP %{http_code} | 时间: %{time_total}s | 速度: %{speed_download} bytes/s\n" \
    "https://huggingface.co" 2>&1 || echo "超时或不可达"

echo ""
echo "[测试3] openslr.org (如果使用):"
timeout 5 curl -s -o /dev/null -w "HTTP %{http_code} | 时间: %{time_total}s | 速度: %{speed_download} bytes/s\n" \
    "https://openslr.org/resources/12" 2>&1 || echo "超时或不可达"

echo ""
echo "=== HF CLI 当前配置 ==="
export PATH="$HOME/.local/bin:$PATH"
hf --version 2>/dev/null || echo "版本未知"

echo ""
echo "=== 系统资源 ==="
echo "CPU核心数: $(nproc)"
echo "内存使用:"
free -h | head -2
echo ""
echo "网络连接数:"
ss -s | head -5
echo ""
echo "磁盘IO (iostat):"
iostat -x 1 1 2>/dev/null | grep -E "^sd|^vd|Device" | head -5 || echo "(iostat未安装)"
''')
print(out)

client.close()
