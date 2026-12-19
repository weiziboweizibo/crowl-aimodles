import paramiko

NAS_IP = "REDACTED_NAS_HOST"
NAS_USER = "REDACTED_USER"
NAS_PASS = "REDACTED_PASSWORD"

def ssh(cmd, t=35):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(NAS_IP, username=NAS_USER, password=NAS_PASS, timeout=t)
    i, o, e = c.exec_command(cmd, timeout=t)
    out = o.read().decode('utf-8', errors='replace')
    err = e.read().decode('utf-8', errors='replace')
    c.close()
    return out, err

out, _ = ssh(r"""
echo "============================================="
echo "  $(date '+%Y-%m-%d %H:%M:%S') 下载状态报告"
echo "============================================="

echo ""
echo "[进程] $(ps aux | grep '[p]ython' | grep -v grep | wc -l)个活跃"
ps aux | grep '[p]ython' | grep -v grep | sort -t'=' -k2 -rn | awk '{printf "  CPU=%5s%% MEM=%5s%%\n", $3, $4}'

echo ""
echo "[下载中]"
for n in voxpopuli codeparrot_clean; do
    f="NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/hf_${n}.log"
    if [ -f "$f" ]; then
        last=$(tail -1 "$f" 2>/dev/null)
        if echo "$last" | grep -q "\[DONE\]"; then echo "  $n ✅完成"
        elif echo "$last" | grep -q "\[ERROR\]"; then echo "  $n ❌失败: ${last:0:50}"
        elif echo "$last" | grep -q "%"; then
            pct=$(echo "$last" | grep -oP '\d+%' | tail -1)
            files=$(echo "$last" | grep -oP '\d+/\d+' | tail -1)
            echo "  $n 🔄 $pct $files"
        elif echo "$last" | grep -q "Fetching"; then
            files=$(echo "$last" | grep -oP '\d+/\d+' | tail -1)
            echo "  $n 🔄 获取文件 $files"
        else echo "  $n ❓ ${last:0:55}"; fi
    fi
done

echo ""
echo "[大小]"
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/
echo "--- 各目录 ---"
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/*/ 2>/dev/null | sort -rh | awk '{printf "  %-35s %s\n", $2, $1}'

# 网速
read rx1 tx1 < /proc/net/dev | grep eth0 | awk '{print $2, $10}'
sleep 2
read rx2 tx2 < /proc/net/dev | grep eth0 | awk '{print $2, $10}'
rx=$(( (rx2-rx1)/2 ))
if [ "$rx" -gt 1048576 ]; then printf "[网速] ↓%.1f MB/s\n" "$(echo "scale=1; $rx/1048576" | bc)"
elif [ "$rx" -gt 1024 ]; then printf "[网速] ↓%.0f KB/s\n" "$((rx/1024))"
else printf "[网速] ↓%d B/s\n" "$rx"; fi

df -h NAS_VOLUME/ | awk 'NR==2{printf "[磁盘] %s/%s (%s可用)\n", $3, $2, $4}'

echo ""
echo "[统计]"
TOTAL_OK=$(grep -rl '\[DONE\]' NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/hf_*.log 2>/dev/null | wc -l)
TOTAL_FAIL=$(grep -rl '\[ERROR\].*Invalid\|restricted' NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/hf_*.log 2>/dev/null | wc -l)
echo "  完成: $TOTAL_OK  失败(认证): $TOTAL_FAIL"

echo "============================================="
""", t=45)
print(out)
