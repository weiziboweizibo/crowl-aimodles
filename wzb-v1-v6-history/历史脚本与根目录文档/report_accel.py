import paramiko

NAS_IP = "REDACTED_NAS_HOST"
NAS_USER = "REDACTED_USER"
NAS_PASS = "REDACTED_PASSWORD"

def ssh(cmd, t=40):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(NAS_IP, username=NAS_USER, password=NAS_PASS, timeout=t)
    i, o, e = c.exec_command(cmd, timeout=t)
    out = o.read().decode('utf-8', errors='replace')
    err = e.read().decode('utf-8', errors='replace')
    c.close()
    return out, err

print("=" * 65)
print("  📊 实时下载进度汇报 + 加速方案")
print("=" * 65)

out, _ = ssh(r"""
echo "============================================="
echo "  $(date '+%Y-%m-%d %H:%M:%S') 实时状态"
echo "============================================="

echo ""
echo "【1】活跃进程详情:"
ps aux | grep '[p]ython' | grep -v grep | while read pid cpu mem cmd; do
    # 获取进程详细信息: 在下载什么、跑了多久
    cmdline=$(cat /proc/$pid/cmdline 2>/dev/null | tr '\0' ' ')
    etime=$(ps -p $pid -o etime= 2>/dev/null | tr -d ' ')
    # 找到对应的日志文件名
    logname=$(echo "$cmdline" | grep -oP 'dl_\K[a-z0-9_]+' | head -1)
    if [ -z "$logname" ]; then
        logname=$(ls NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/hf_*.log 2>/dev/null | while read f; do
            pid_in_log=$(head -1 "$f" 2>/dev/null) 
            echo "$logname"
        done | head -1)
    fi
    printf "  PID=%s CPU=%5s%% MEM=%4s%% 运行=%s\n" "$pid" "$cpu" "$mem" "$etime"
done

echo ""
echo "【2】各数据集最新进度:"
for f in $(ls -t NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/hf_*.log 2>/dev/null); do
    bn=$(basename "$f" .log)
    lines=$(wc -l < "$f")
    
    # 取最后3行判断详细状态
    last3=$(tail -3 "$f" 2>/dev/null)
    last1=$(tail -1 "$f" 2>/dev/null)
    
    if echo "$last1" | grep -q "\[DONE\]"; then
        status="✅完成"
        detail="$last1"
    elif echo "$last1" | grep -q "\[ERROR\]\|Invalid\|restricted"; then
        status="❌失败"
        detail="$(echo "$last1" | cut -c1-55)"
    elif echo "$last3" | grep -q "Fetching.*%"; then
        # 提取进度百分比和速度
        pct=$(echo "$last3" | grep -oP '\d+%' | tail -1)
        speed=$(echo "$last3" | grep -oP '[\d.]+it/s' | tail -1)
        files=$(echo "$last3" | grep -oP '(\d+)/(\d+)' | tail -1)
        if [ -n "$pct" ]; then
            status="🔄$pct"
        else
            status="🔄下载中"
        fi
        detail="${files} ${speed}"
    elif echo "$last3" | grep -q "Fetching"; then
        status="🔄获取文件列表"
        detail="$last1"
    elif echo "$last1" | grep -q "warnings.warn"; then
        status="🔄准备就绪"
        detail="$last1"
    elif echo "$last1" | grep -q "Retrying"; then
        status="⚠️重试"
        detail="$last1"
    elif echo "$last1" | grep -q "\[START\]"; then
        status="⏳启动"
        detail="$last1"
    else
        status="❓"
        detail="${last1:0:50}"
    fi
    
    printf "  %-22s %s\n" "[$bn]" "$status"
    [ -n "$detail" ] && [ "$status" != "✅完成" ] && [ "$status" != "❌失败" ] && printf "     %s\n" "$detail"
done

echo ""
echo "【3】目录大小变化 (实时):"
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/*/ 2>/dev/null | sort -rh

echo ""
echo "【4】总览:"
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/ 2>/dev/null
df -h NAS_VOLUME/ | awk 'NR==2{printf "  磁盘: 已用%s/%s (%s)\n", $3, $2, $5}'

echo ""
echo "【5】网络实时速率 (采样3秒):"
read rx1 tx1 < /proc/net/dev | grep eth0 | awk '{print $2, $10}'
sleep 3
read rx2 tx2 < /proc/net/dev | grep eth0 | awk '{print $2, $10}'
rx=$(( (rx2 - rx1) / 3 ))
tx=$(( (tx2 - tx1) / 3 ))
if [ "$rx" -gt 1048576 ]; then
    printf "  ↓ %.1f MB/s  ↑ " "$(echo "scale=1; $rx/1048576" | bc)"
else
    printf "  ↓ %.0f KB/s  ↑ " "$((rx/1024))"
fi
if [ "$tx" -gt 1048576 ]; then
    printf "%.1f MB/s\n" "$(echo "scale=1; $tx/1048576" | bc)"
else
    printf "%d B/s\n" "$tx"
fi

echo ""
echo "【6】Wikipedia后台任务:"
ps aux | grep '[c]url.*wiki' | grep -v grep | wc -x | xargs -I{} echo "  curl wiki 进程: {}个"

# 检查哪些wiki文件正在写入(最近修改的)
echo "  最近修改的wiki文件:"
find NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/wiki_*.bz2 -mmin -30 -exec ls -lh {} \; 2>/dev/null | head -5

echo ""
echo "============================================="
""", t=50)
print(out)
