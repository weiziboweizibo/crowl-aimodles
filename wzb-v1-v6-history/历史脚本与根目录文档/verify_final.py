import paramiko

NAS_IP = "REDACTED_NAS_HOST"
NAS_USER = "REDACTED_USER"
NAS_PASS = "REDACTED_PASSWORD"

def ssh(cmd, t=90):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(NAS_IP, username=NAS_USER, password=NAS_PASS, timeout=t)
    i, o, e = c.exec_command(cmd, timeout=t)
    out = o.read().decode('utf-8', errors='replace')
    err = e.read().decode('utf-8', errors='replace')
    c.close()
    return out, err

# 用单次命令完成所有检查，避免变量展开问题
cmd = r'''
echo "============================================="
echo "  数据集完整性验证 $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================="

BASE="NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

echo ""
echo "[1] raw/ 各子目录大小+文件数:"
du -sh $BASE/*/ 2>/dev/null | sort -rh | while read sz dir; do
    dn=$(basename "$dir")
    fc=$(find "$dir" -type f 2>/dev/null | wc -l)
    printf "  %-32s %8s  %5s files\n" "$dn" "$sz" "$fc"
done

echo ""
echo "[2] 异常文件检测:"
INC=$(find $BASE -name '*.incomplete' -type f 2>/dev/null | wc -l)
ZERO=$(find $BASE -type f -empty 2>/dev/null | wc -l)
TINY=$(find $BASE -type f -size -100c ! -name '*.json' ! -name '*.md' ! -name '.git*' ! -name '*.txt' ! -name '*.csv' 2>/dev/null | wc -l)
printf "  .incomplete: %s\n" "$INC"
printf "  空文件(0B):   %s\n" "$ZERO"
printf "  可疑小文件:   %s\n" "$TINY"
if [ "$INC" -gt 0 ]; then find $BASE -name '*.incomplete' -ls 2>/dev/null; fi
if [ "$ZERO" -gt 0 ]; then find $BASE -type f -empty -ls 2>/dev/null | head -10; fi

echo ""
echo "[3] 核心数据集深度验证:"

# FLEURS
F="$BASE/d_dialects/fleurs"
if [ -d "$F" ]; then
    LANGS=$(ls -d $FDATA_ROOT/*/ 2>/dev/null | wc -l)
    PQ=$(find $F -name '*.parquet' 2>/dev/null | wc -l)
    AT=$(find $F -name 'train.tar.gz' -size +1M 2>/dev/null | wc -l)
    TSV=$(find $F -name '*.tsv' -size +50c 2>/dev/null | wc -l)
    SZ=$(du -sh $F 2>/dev/null | cut -f1)
    echo "  FLEURS:     $SZ | ${LANGS}语言 | ${PQ}parquet | ${AT}audio_tar | ${TSV}tsv"
fi

# VoxPopuli
V="$BASE/d_dialects/voxpopuli"
if [ -d "$V" ]; then
    VF=$(find $V -type f 2>/dev/null | wc -l)
    VPQ=$(find $V -name '*.parquet' 2>/dev/null | wc -l)
    VA=$(find $V \( -name '*.wav' -o -name '*.mp3' \) 2>/dev/null | wc -l)
    VSZ=$(du -sh $V 2>/dev/null | cut -f1)
    echo "  VoxPopuli:  $VSZ | ${VF}总文件 | ${VPQ}parquet | ${VA}音频"
fi

# OpenWebText
O="$BASE/b_text/openwebtext"
if [ -d "$O" ]; then
    OJ=$(find $O \( -name '*.json' -o -name '*.json.gz' -o -name '*.jsonl' -o -name '*.jsonl.gz' \) 2>/dev/null | wc -l)
    OSZ=$(du -sh $O 2>/dev/null | cut -f1)
    echo "  OpenWebText: $OSZ | ${OJ}个JSON/JSONL"
fi

# PILE
P="$BASE/b_text/pile"
if [ -d "$P" ]; then
    PJ=$(find $P \( -name '*.jsonl' -o -name '*.jsonl.gz' \) 2>/dev/null | wc -l)
    PSZ=$(du -sh $P 2>/dev/null | cut -f1)
    echo "  PILE:       $PSZ | ${PJ}个JSONL"
fi

# CodeParrot-Clean
C="$BASE/c_code/codeparrot_clean"
if [ -d "$C" ]; then
    CPQ=$(find $C -name '*.parquet' 2>/dev/null | wc -l)
    CSZ=$(du -sh $C 2>/dev/null | cut -f1)
    echo "  CodeParrot: $CSZ | ${CPQ}个parquet"
fi

# RedPajama
R="$BASE/b_text/redpajama"
if [ -d "$R" ]; then
    RF=$(find $R -type f 2>/dev/null | wc -l)
    RSZ=$(du -sh $R 2>/dev/null | cut -f1)
    echo "  RedPajama:  $RSZ | ${RF}个文件"
fi

# CommonVoice17
CV="$BASE/d_dialects/commonvoice"
if [ -d "$CV" ]; then
    CVF=$(find $CV -type f 2>/dev/null | wc -l)
    CVSZ=$(du -sh $CV 2>/dev/null | cut -f1)
    echo "  CommonVoice: $CVSZ | ${CVF}个文件"
fi

# PG19
PG="$BASE/b_text/pg19"
if [ -d "$PG" ]; then
    PGF=$(find $PG -type f 2>/dev/null | wc -l)
    PGSZ=$(du -sh $PG 2>/dev/null | cut -f1)
    echo "  PG-19:      $PGSZ | ${PGF}个文件"
fi

echo ""
echo "[4] 重复/残留检测:"
for p in the_stack_v1 the_stack_v2 the_stack_v3; do
    d="$BASE/c_code/$p"
    if [ -d "$d" ] && [ "$(ls -A $d 2>/dev/null)" ]; then
        DSZ=$(du -sh $d 2>/dev/null | cut -f1)
        DFC=$(find $d -type f 2>/dev/null | wc -l)
        echo "  ⚠️  残留: c_code/$p ($DSZ, $DFC files)"
    fi
done
for p in voxpopuli voxpopuli_v2; do
    d="$BASE/d_dialects/$p"
    if [ -d "$d" ] && [ "$(ls -A $d 2>/dev/null)" ]; then
        DSZ=$(du -sh $d 2>/dev/null | cut -f1)
        DFC=$(find $d -type f 2>/dev/null | wc -l)
        echo "  ⚠️  残留: d_dialects/$p ($DSZ, $DFC files)"
    fi
done

# raw/raw 嵌套
if [ -d "$BASE/raw/" ] && [ "$(ls -A $BASE/raw/ 2>/dev/null)" ]; then
    RSZ=$(du -sh $BASE/raw/ 2>/dev/null | cut -f1)
    echo "  ⚠️  嵌套: raw/raw/ ($RSZ)"
else
    echo "  ✅ 无raw/raw嵌套"
fi

echo ""
echo "[5] 总览:"
TOTAL=$(du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/ 2>/dev/null | cut -f1)
echo "  v42_infinite_dataset 总计: $TOTAL"
df -h NAS_VOLUME/ | tail -1 | awk '{printf "  磁盘: 已用%s/%s (%s可用)\n", $3, $2, $4}'

ISSUES=$((INC + ZERO + TINY))
echo ""
echo "============================================="
if [ "$ISSUES" -eq 0 ]; then
    echo "  ✅ 验证通过! 0问题!"
else
    echo "  ⚠️  发现 $ISSUES 个问题需要处理"
fi
echo "============================================="
'''

print("执行验证...")
out, _ = ssh(cmd, t=120)
print(out)
