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

print("=" * 65)
print("  📡 持续监控 - 实时下载进度")
print("=" * 65)

out, _ = ssh(r"""
echo "============================================="
echo "  $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================="

echo ""
echo "【活跃进程】"
ps aux | grep '[p]ython' | grep -v grep | awk '{
    printf "  PID=%s CPU=%5.1f%% MEM=%5.1f%%\n", $2, $3, $4
}' | sort -t'=' -k2 -rn
PROC_COUNT=$(ps aux | grep '[p]ython' | grep -v grep | wc -l)
echo "  共 $PROC_COUNT 个进程"

echo ""
echo "【数据集状态】"
for f in $(ls -t NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/hf_*.log 2>/dev/null); do
    bn=$(basename "$f" .log)
    last=$(tail -1 "$f" 2>/dev/null)
    if echo "$last" | grep -q "\[DONE\]"; then s="✅DONE"
    elif echo "$last" | grep -q "\[ERROR\]\|Invalid\|restricted"; then s="❌FAIL"
    elif echo "$last" | grep -q "%"; then
        pct=$(echo "$last" | grep -oP '\d+%' | tail -1)
        spd=$(echo "$last" | grep -oP '[\d.]+it/s' | tail -1)
        s="🔄${pct:-DL} ${spd:-}"
    elif echo "$last" | grep -q "Fetching"; then s="🔄DL"
    elif echo "$last" | grep -q "warnings.warn"; then s="🔄INIT"
    else s="❓${last:0:30}"
    fi
    printf "  %-22s %s\n" "$bn" "$s"
done

echo ""
echo "【目录大小】"
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/*/ 2>/dev/null | sort -rh | awk '{printf "  %-35s %s\n", $2, $1}'

echo ""
echo "【总览】"
TOTAL=$(du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/ 2>/dev/null | cut -f1)
echo "  总计: $TOTAL"

# 网络速率
read rx1 tx1 < /proc/net/dev | grep eth0 | awk '{print $2, $10}'
sleep 2
read rx2 tx2 < /proc/net/dev | grep eth0 | awk '{print $2, $10}'
rx=$(( (rx2-rx1)/2 ))
if [ "$rx" -gt 1048576 ]; then printf "  网速: %.1f MB/s\n" "$(echo "scale=1; $rx/1048576" | bc)"
elif [ "$rx" -gt 1024 ]; then printf "  网速: %.0f KB/s\n" "$((rx/1024))"
else echo "  网速: ${rx} B/s"; fi

df -h NAS_VOLUME/ | awk 'NR==2{printf "  磁盘: %s/%s (%s) 剩余%s\n", $3, $2, $5, $4}'

echo "============================================="
""", t=45)
print(out)

# 检查是否有刚完成或新失败的，给出摘要
lines = out.split('\n')
done_count = sum(1 for l in lines if '✅DONE' in l)
fail_count = sum(1 for l in lines if '❌FAIL' in l)
dl_count = sum(1 for l in lines if '🔄' in l)

print(f"\n📊 摘要: {done_count}完成 | {dl_count}下载中 | {fail_count}失败(需认证)")
