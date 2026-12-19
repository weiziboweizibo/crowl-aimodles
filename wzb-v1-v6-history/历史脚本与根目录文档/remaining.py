import paramiko

NAS_IP = "REDACTED_NAS_HOST"
NAS_USER = "REDACTED_USER"
NAS_PASS = "REDACTED_PASSWORD"

def ssh(cmd, t=45):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(NAS_IP, username=NAS_USER, password=NAS_PASS, timeout=t)
    i, o, e = c.exec_command(cmd, timeout=t)
    out = o.read().decode('utf-8', errors='replace')
    err = e.read().decode('utf-8', errors='replace')
    c.close()
    return out, err

out, _ = ssh(r"""
echo "$(date '+%H:%M:%S') === 剩余任务分析 ==="

echo ""
echo "[1] 活跃进程:"
ps aux | grep '[p]ython' | grep -v grep | awk '{
    printf "  PID=%s CPU=%5s%% MEM=%5s%%\n", $2, $3, $4
}'

echo ""
echo "[2] 所有数据集最终状态 (分类):"

DONE_COUNT=0
FAIL_AUTH=0
FAIL_CONN=0
IN_PROGRESS=0
METADATA_ONLY=0

for f in $(ls -t NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/hf_*.log 2>/dev/null); do
    bn=$(basename "$f" .log)
    
    # 读取最后几行判断状态
    last1=$(tail -1 "$f" 2>/dev/null)
    last3=$(tail -3 "$f" 2>/dev/null)
    
    if echo "$last1" | grep -q "\[DONE\]"; then
        DONE_COUNT=$((DONE_COUNT+1))
        status="✅"
        detail="完成"
    elif echo "$last1" | grep -q "\[SKIP-AUTH\]\|Invalid username\|restricted"; then
        FAIL_AUTH=$((FAIL_AUTH+1))
        status="🔒"
        detail="需认证"
    elif echo "$last1" | grep -q "\[ERROR\].*closed connection\|timed out\|110"; then
        # 检查是否有实际文件(可能之前已下完)
        dirpath=$(find NAS_VOLUME/科研素材/v42_infinite_dataset/raw/ -maxdepth 3 -type d -name "$bn" 2>/dev/null | head -1)
        if [ -n "$dirpath" ]; then
            sz=$(du -sh "$dirpath" 2>/dev/null | cut -f1)
            fc=$(find "$dirpath" -type f 2>/dev/null | wc -l)
            if [ "$fc" -gt 10 ] && [ "$sz" != "4.0K" ]; then
                DONE_COUNT=$((DONE_COUNT+1))
                status="⚠️RC"
                detail="断连但已有${sz}(${fc}f)"
            else
                FAIL_CONN=$((FAIL_CONN+1))
                status="❌DC"
                detail="断连(空)"
            fi
        else
            FAIL_CONN=$((FAIL_CONN+1))
            status="❌DC"
            detail="断连"
        fi
    elif echo "$last3" | grep -q "%\|Fetching"; then
        IN_PROGRESS=$((IN_PROGRESS+1))
        pct=$(echo "$last3" | grep -oP '\d+%' | tail -1)
        files=$(echo "$last3" | grep -oP '\d+/\d+' | tail -1)
        status="🔄"
        detail="${pct:-进行中} ${files:-}"
    elif echo "$last1" | grep -q "\[ERROR\]"; then
        FAIL_CONN=$((FAIL_CONN+1))
        status="❌ERR"
        detail="${last1:0:40}"
    else
        # 可能是元数据下载
        dirpath=$(find NAS_VOLUME/科研素材/v42_infinite_dataset/raw/ -maxdepth 3 -type d -name "$bn" 2>/dev/null | head -1)
        if [ -n "$dirpath" ]; then
            sz=$(du -sh "$dirpath" 2>/dev/null | cut -f1)
            fc=$(find "$dirpath" -type f 2>/dev/null | wc -l)
            if [ "$fc" -le 5 ] && [ "${sz%% *}" -lt 1048576 ]; then
                METADATA_ONLY=$((METADATA_ONLY+1))
                status="📄"
                detail="仅元数据 ${sz}"
            else
                DONE_COUNT=$((DONE_COUNT+1))
                status="✅?"
                detail="${sz} ${fc}f"
            fi
        else
            METADATA_ONLY=$((METADATA_ONLY+1))
            status="❓"
            detail="未知"
        fi
    fi
    
    printf "  [%-24s] %s %s\n" "$bn" "$status" "$detail"
done

echo ""
echo "============================================="
echo "  统计汇总:"
echo "  ✅ 完成:       $DONE_COUNT"
echo "  🔄 下载中:     $IN_PROGRESS"
echo "  🔒 需认证:     $FAIL_AUTH (已用替代覆盖)"
echo "  ❌ 断连/失败:   $FAIL_CONN"
echo "  📄 仅元数据:   $METADATA_ONLY (LFS大文件)"
echo "============================================="

echo ""
echo "[3] 元数据-only详情(LFS无法从hf-mirror下载):"
for n in pile redpajama pg19 cv17_v2; do
    f="NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/hf_${n}.log"
    if [ -f "$f" ]; then
        last=$(tail -1 "$f" 2>/dev/null)
        if echo "$last" | grep -q "\[DONE\]"; then
            dp=$(find NAS_VOLUME/科研素材/v42_infinite_dataset/raw/ -maxdepth 3 -type d -name "$(echo $n | sed 's/_v2//')" 2>/dev/null | head -1)
            [ -z "$dp" ] && dp=$(find NAS_VOLUME/科研素材/v42_infinite_dataset/raw/ -maxdepth 3 -type d -name "$n" 2>/dev/null | head -1)
            if [ -n "$dp" ]; then
                sz=$(du -sh "$dp" 2>/dev/null | cut -f1)
                fc=$(find "$dp" -type f 2>/dev/null | wc -l)
                echo "  $n → $sz ($fc files)"
            fi
        fi
    fi
done

echo ""
echo "[4] 总大小 & 磁盘:"
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/
df -h NAS_VOLUME/ | tail -1
""", t=60)
print(out)
