import paramiko
import time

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

# 连续3次采样，间隔60秒
for round_num in range(1, 4):
    out, _ = ssh(r"""
echo "============================================="
echo "  $(date '+%H:%M:%S') 监控 #""" + str(round_num) + r"""
echo "============================================="

# 进程
echo ""
echo "[进程] $(ps aux | grep '[p]ython' | grep -v grep | wc -l)个活跃"
ps aux | grep '[p]ython' | grep -v grep | sort -t'=' -k2 -rn | awk '{printf "  CPU=%5s%% MEM=%5s%%\n", $3, $4}'

# 关键下载数据集
echo ""
echo "[下载中]"
for n in voxpopuli thestack_v3 chatbot_arena; do
    f="NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/hf_${n}.log"
    if [ -f "$f" ]; then
        last3=$(tail -3 "$f" 2>/dev/null)
        last1=$(tail -1 "$f" 2>/dev/null)
        if echo "$last1" | grep -q "\[DONE\]"; then
            printf "  %-18s ✅完成\n" "$n"
        elif echo "$last1" | grep -q "\[ERROR\]\|Invalid"; then
            printf "  %-18s ❌失败\n" "$n"
        elif echo "$last3" | grep -q "%"; then
            pct=$(echo "$last3" | grep -oP '\d+%' | tail -1)
            spd=$(echo "$last3" | grep -oP '[\d.]+it/s' | tail -1)
            files=$(echo "$last3" | grep -oP '\d+/\d+' | tail -1)
            printf "  %-18s 🔄 %s %s %s\n" "$n" "${pct:-DL}" "${files:-}" "${spd:-}"
        elif echo "$last3" | grep -q "Fetching"; then
            files=$(echo "$last3" | grep -oP '\d+/\d+' | tail -1)
            spd=$(echo "$last3" | grep -oP '[\d.]+it/s' | tail -1)
            printf "  %-18s 🔄 获取文件 %s %s\n" "$n" "${files:-}" "${spd:-}"
        else
            printf "  %-18s %s\n" "$n" "${last1:0:50}"
        fi
    fi
done

# 大小
echo ""
echo "[大小]"
printf "  总计: %s\n" "$(du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/ 2>/dev/null | cut -f1)"
printf "  方言: %s\n" "$(du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/ 2>/dev/null | cut -f1)"
printf "  文本: %s\n" "$(du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/ 2>/dev/null | cut -f1)"
printf "  代码: %s\n" "$(du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/ 2>/dev/null | cut -f1)"

# 网速
read rx1 tx1 < /proc/net/dev | grep eth0 | awk '{print $2, $10}'
sleep 2
read rx2 tx2 < /proc/net/dev | grep eth0 | awk '{print $2, $10}'
rx=$(( (rx2-rx1)/2 ))
if [ "$rx" -gt 1048576 ]; then printf "  网速: ↓%.1f MB/s\n" "$(echo "scale=1; $rx/1048576" | bc)"
elif [ "$rx" -gt 1024 ]; then printf "  网速: ↓%.0f KB/s\n" "$((rx/1024))"
else printf "  网速: ↓%d B/s\n" "$rx"; fi

df -h NAS_VOLUME/ | awk 'NR==2{printf "  磁盘: %s/%s (%s)\n", $3, $2, $5}'

echo "============================================="
""", t=45)
    
    print(out)
    
    if round_num < 3:
        print(f"\n⏳ 等待60秒后第{round_num+1}次检查...")
        time.sleep(60)
