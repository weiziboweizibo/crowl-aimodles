import paramiko

NAS_IP = "REDACTED_NAS_HOST"
NAS_USER = "REDACTED_USER"
NAS_PASS = "REDACTED_PASSWORD"

def ssh(cmd, t=30):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(NAS_IP, username=NAS_USER, password=NAS_PASS, timeout=t)
    i, o, e = c.exec_command(cmd, timeout=t)
    out = o.read().decode('utf-8', errors='replace')
    err = e.read().decode('utf-8', errors='replace')
    c.close()
    return out, err

print("=" * 65)
print("  📊 NAS下载实时进度报告")
print("=" * 65)

out, _ = ssh(r"""
echo "============================================="
echo "  $(date '+%Y-%m-%d %H:%M:%S') 实时状态"
echo "============================================="

echo ""
echo "【1】活跃下载进程:"
ps aux | grep '[p]ython' | grep -v grep | awk '{
    printf "  PID=%s CPU=%5.1f%% MEM=%5.1f%%\n", $2, $3, $4
}' | head -10
if [ $(ps aux | grep '[p]ython' | grep -v grep | wc -l) -eq 0 ]; then
    echo "  (无Python进程运行)"
fi

echo ""
echo "【2】各数据集详细状态:"

# 遍历所有hf日志
for f in $(ls -t NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/hf_*.log 2>/dev/null); do
    bn=$(basename "$f" .log)
    lines=$(wc -l < "$f" 2>/dev/null)
    
    # 取最后几行判断状态
    last1=$(tail -1 "$f" 2>/dev/null)
    last2=$(tail -2 "$f" 2>/dev/null | head -1)
    last3=$(tail -3 "$f" 2>/dev/null | head -1)
    
    # 状态判断
    if echo "$last1" | grep -q "\[DONE\]"; then
        status="✅完成"
        detail="$last1"
    elif echo "$last1" | grep -q "\[ERROR\]\|Invalid username\|restricted"; then
        status="❌失败"
        detail="$(echo "$last1" | cut -c1-60)"
    elif echo "$last1" | grep -q "Fetching.*%"; then
        status="🔄下载中"
        detail="$last1"
    elif echo "$last1" | grep -q "Fetching"; then
        status="🔄获取文件列表"
        # 从上一行或当前行提取进度
        progress=$(echo "$last1" | sed 's/.*Fetching \([0-9]*\) files:.*/\1 files/')
        pct=$(echo "$last1" | grep -oP '\d+%' | tail -1)
        if [ -n "$pct" ]; then
            status="🔄$pct"
        fi
        detail="$last1"
    elif echo "$last1" | grep -q "Retrying"; then
        status="⚠️重试中"
        detail="$last1"
    elif echo "$last1" | grep -q "\[START\]"; then
        status="⏳刚启动"
        detail="$last1"
    else
        status="❓"
        detail="${last1:0:55}"
    fi
    
    printf "  %-22s %s\n" "[$bn]" "$status"
    [ -n "$detail" ] && printf "     %s\n" "$detail"
done

echo ""
echo "【3】raw/ 各子目录大小 (按大小排序):"
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/*/ 2>/dev/null | sort -rh | while read sz dir; do
    bn=$(basename "$dir")
    printf "  %-35s %s\n" "$bn" "$sz"
done

echo ""
echo "【4】总览:"
TOTAL=$(du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/ 2>/dev/null | cut -f1)
echo "  v42_infinite_dataset 总计: $TOTAL"

echo ""
echo "【5】磁盘空间:"
df -h NAS_VOLUME/ | awk 'NR==2{printf "  已用: %s / %s (%s)\n", $3, $2, $5}'

echo ""
echo "【6】网络活动 (实时流量):"
# 测量2秒内的网络变化
read rx1 tx1 < /proc/net/dev | grep eth0 | awk '{print $2, $10}'
sleep 2
read rx2 tx2 < /proc/net/dev | grep eth0 | awk '{print $2, $10}'
rx_rate=$(( (rx2 - rx1) / 2 ))
tx_rate=$(( (tx2 - tx1) / 2 ))
if [ $rx_rate -gt 1048576 ]; then
    printf "  ↓ 接收: %.1f MB/s\n" "$(echo "scale=1; $rx_rate/1048576" | bc)"
elif [ $rx_rate -gt 1024 ]; then
    printf "  ↓ 接收: %.1f KB/s\n" "$(echo "scale=1; $rx_rate/1024" | bc)"
else
    echo "  ↓ 接收: ${rx_rate} B/s"
fi

if [ $tx_rate -gt 1048576 ]; then
    printf "  ↑ 发送: %.1f MB/s\n" "$(echo "scale=1; $tx_rate/1048576" | bc)"
elif [ $tx_rate -gt 1024 ]; then
    printf "  ↑ 发送: %.1f KB/s\n" "$(echo "scale=1; $tx_rate/1024" | bc)"
else
    echo "  ↑ 发送: ${tx_rate} B/s"
fi

echo ""
echo "============================================="
""", t=40)
print(out)
