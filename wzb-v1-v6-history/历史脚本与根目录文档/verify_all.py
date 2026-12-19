import paramiko

NAS_IP = "REDACTED_NAS_HOST"
NAS_USER = "REDACTED_USER"
NAS_PASS = "REDACTED_PASSWORD"
BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

def ssh(cmd, t=120):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(NAS_IP, username=NAS_USER, password=NAS_PASS, timeout=t)
    i, o, e = c.exec_command(cmd, timeout=t)
    out = o.read().decode('utf-8', errors='replace')
    err = e.read().decode('utf-8', errors='replace')
    c.close()
    return out, err

print("=" * 70)
print("  🔍 数据集完整性全面验证")
print("  检查: 完整性 / 重复 / 缺损 / 空目录")
print("=" * 70)

# ===== 第一部分: 各数据集详细扫描 =====
print("\n[1/5] 各数据集详细扫描...\n")

scan_cmd = r'''
BASE="''' + BASE + r'''"

echo "============================================="
echo "  数据集完整性详细报告"
echo "============================================="

echo ""
echo "【A】每个子目录的文件统计:"
printf "%-40s %8s %10s %10s %8s\n" "目录" "文件数" "总大小" "最大文件" "空文件"
printf "%-40s %8s %10s %10s %8s\n" "$(printf '%0.1s' {1..40})" "---" "-----" "-------" "-----"

for d in "$BASE"/*/; do
    [ -d "$d" ] || continue
    dn=$(basename "$d")
    
    # 基本统计
    total_files=$(find "$d" -type f 2>/dev/null | wc -l)
    total_size=$(du -sb "$d" 2>/dev/null | cut -f1)
    max_file=$(find "$d" -type f -exec ls -lS {} \; 2>/dev/null | head -2 | tail -1 | awk '{print $5}')
    empty_files=$(find "$d" -type f -empty 2>/dev/null | wc -l)
    
    # 格式化大小
    ts=$(numfmt --to=iec $total_size 2>/dev/null || echo "${total_size}B")
    mf=$(numfmt --to=iec $max_file 2>/dev/null || echo "${max_file}B")
    
    printf "%-40s %8s %10s %10s %8s\n" "$dn" "$total_files" "$ts" "$mf" "$empty_files"
done | sort -t'|' -k2 -rn

echo ""
echo "【B】各数据集内部结构 (前3层):"
for d in "$BASE"/*/; do
    [ -d "$d" ] || continue
    dn=$(basename "$d")
    sz=$(du -sh "$d" 2>/dev/null | cut -f1)
    
    # 列出直接子目录和关键文件
    subdirs=$(ls -d "$d"/*/ 2>/dev/null | wc -l)
    keyfiles=$(ls "$d"*.* 2>/dev/null | wc -l)
    
    if [ "$subdirs" -gt 0 ]; then
        # 有子目录的，显示子目录大小
        subsz=$(du -sh "$d"/*/ 2>/dev/null | sort -rh | head -3 | awk '{print $2": "$1}')
        printf "  %-30s %6s (%d子目录) %s\n" "$dn" "$sz" "$subdirs" "$subsz"
    else
        # 无子目录的，显示文件数
        files=$(find "$d" -maxdepth 1 -type f 2>/dev/null | wc -l)
        printf "  %-30s %6s (%d文件)\n" "$dn" "$sz" "$files"
    fi
done

echo ""
echo "【C】损坏/异常文件检测:"

# .incomplete 文件
inc_count=0
inc_list=""
for f in $(find "$BASE" -name '*.incomplete' -type f 2>/dev/null); do
    inc_count=$((inc_count+1))
    sz=$(stat -c%s "$f" 2>/dev/null || echo 0)
    inc_list="${inc_list}\n  ${f#$BASE/} ($(numfmt --to=iec $sz 2/dev/null))"
done
if [ "$inc_count" -gt 0 ]; then
    echo "  ⚠️  .incomplete 文件: $inc_count 个"
    echo -e "$inc_list"
else
    echo "  ✅ 无 .incomplete 文件"
fi

# 0字节文件
zero_count=0
zero_list=""
for f in $(find "$BASE" -type f -empty 2>/dev/null); do
    zero_count=$((zero_count+1))
    zero_list="${zero_list}\n  ${f#$BASE/}"
done
if [ "$zero_count" -gt 0 ]; then
    echo "  ⚠️  空文件(0字节): $zero_count 个"
    echo -e "$zero_list" | head -15
    [ "$zero_count" -gt 15 ] && echo "  ... 还有 $((zero_count-15))个"
else
    echo "  ✅ 无空文件"
fi

# 极小文件(<100字节, 可能是错误页面)
tiny_count=0
for f in $(find "$BASE" -type f -size -100c ! -name '*.json' ! -name '*.md' ! -name '.git*' 2>/dev/null); do
    tiny_count=$((tiny_count+1))
done
if [ "$tiny_count" -gt 0 ]; then
    echo "  ⚠️  可疑小文件(<100B,非元数据): $tiny_count 个"
else
    echo "  ✅ 无可疑小文件"
fi

echo ""
echo "【D】空目录(可能下载失败):"
empty_dirs=""
ed_count=0
for d in "$BASE"/*/*/; do
    [ -d "$d" ] || continue
    fc=$(find "$d" -maxdepth 1 -type f 2>/dev/null | wc -l)
    dc=$(find "$d" -maxdepth 1 -type d 2>/dev/null | wc -l)
    if [ "$fc" -eq 0 ] && [ "$dc" -le 1 ]; then
        ed_count=$((ed_count+1))
        empty_dirs="${empty_dirs}\n  ${d#$BASE/}"
    fi
done
if [ "$ed_count" -gt 0 ]; then
    echo "  ⚠️  空目录: $ed_count 个"
    echo -e "$empty_dirs"
else
    echo "  ✅ 无空目录"
fi
'''

out, _ = ssh(scan_cmd, t=120)
print(out)

# ===== 第二部分: 重复检测 =====
print("\n[2/5] 检测重复数据集...")

dup_cmd = r'''
BASE="''' + BASE + r'''"

echo "【E】潜在重复数据集检测:"
echo "(基于名称相似性和内容重叠)"

# 已知的数据集映射关系
echo ""
echo "  --- 已知关系 ---"
echo "  b_text/hplt_3.0     → HPLT/HPLT3.0 (多语言预训练)"
echo "  b_text/wikitext103   → wikitext/wikitext-103-v1"
echo "  b_text/pg19          → deepmind/pg19"
echo "  b_text/openwebtext   → Skylion007/openwebtext"
echo "  b_text/pile          → EleutherAI/pile"
echo "  b_text/redpajama     → togethercomputer/RedPajama-Data-1T"
echo "  b_text/tulu_v2       → allenai/tulu-v2-sft-mixture"
echo "  c_code/the_stack_v1  → bigcode/the-stack (❌LFS未同步)"
echo "  c_code/codealpaca    → HuggingFaceH4/CodeAlpaca_20K"
echo "  c_code/apps          → codeparrot/apps"
echo "  c_code/refinecode    → OpenCoder-LLM/RefineCode-code-corpus-meta"
echo "  c_code/codeparrot_clean → codeparrot/codeparrot-clean"
echo "  d_dialects/fleurs   → google/fleurs"
echo "  d_dialects/commonvoice → mozilla-foundation/common_voice_17_0"
echo "  d_dialects/voxpopuli → facebook/voxpopuli"
echo "  d_dialects/cantoasr → longmaodata/Cantonese-ASR (❌受限)"
echo "  d_dialects/flores    → facebook/flores"

# 检查实际存在的重复
echo ""
echo "  --- 实际重复检查 ---"

# the_stack 多次尝试
for p in the_stack_v1 the_stack_v2 the_stack_v3; do
    d="$BASE/c_code/$p"
    if [ -d "$p" ] && [ "$(ls -A "$d" 2>/dev/null)" ]; then
        sz=$(du -sh "$d" 2>/dev/null | cut -f1)
        echo "  ⚠️  c_code/$p 存在 ($sz) - 可能是the_stack的重试残留"
    fi
done

# voxpopuli 多次尝试
for p in voxpopuli voxpopuli_v2; do
    d="$BASE/d_dialects/$p"
    if [ -d "$d" ] && [ "$(ls -A "$d" 2>/dev/null)" ]; then
        sz=$(du -sh "$d" 2>/dev/null | cut -f1)
        echo "  ⚠️  d_dialects/$p 存在 ($sz) - 可能是重试残留"
    fi
done
'''

out, _ = ssh(dup_cmd, t=30)
print(out)

# ===== 第三部分: 关键数据集深度验证 =====
print("\n[3/5] 关键数据集深度验证...")

deep_cmd = r'''
BASE="''' + BASE + r'''"

echo "【F】核心大数据集验证:"

# FLEURS
echo ""
echo "--- FLEURS (语音多语言) ---"
FLEURS="$BASE/d_dialects/fleurs"
if [ -d "$FLEURS" ]; then
    lang_dirs=$(ls -d "$FLEURS"DATA_ROOT/*/ 2>/dev/null | wc -l)
    parquet_count=$(find "$FLEURS" -name '*.parquet' 2>/dev/null | wc -l)
    audio_tars=$(find "$FLEURS" -name 'train.tar.gz' -size +1M 2>/dev/null | wc -l)
    tsv_files=$(find "$FLEURS" -name '*.tsv' -size +100c 2>/dev/null | wc -l)
    fleurs_sz=$(du -sh "$FLEURS" 2>/dev/null | cut -f1)
    echo "  大小: $fleurs_sz"
    echo "  语言目录: $lang_dirs"
    echo "  Parquet: $parquet_count 个"
    echo "  Audio tar.gz(>1MB): $audio_tars 个"
    echo "  TSV元数据: $tsv_files 个"
    # 检查每个语言是否都有音频
    missing_audio=0
    for ld in "$FLEURS"DATA_ROOT/*/; do
        [ -d "$ld" ] || continue
        tar="$ld""audio/train.tar.gz"
        [ -f "$tar" ] && [ "$(stat -c%s "$tar" 2>/dev/null || echo 0)" -lt 1048576 ] && missing_audio=$((missing_audio+1))
        [ ! -f "$tar" ] && missing_audio=$((missing_audio+1))
    done
    [ "$missing_audio" -gt 0 ] && echo "  ⚠️  $missing_audio 个语言缺少完整音频tar.gz" || echo "  ✅ 音频文件完整"
fi

# VoxPopuli
echo ""
echo "--- VoxPopuli (多语言ASR) ---"
VOX="$BASE/d_dialects/voxpopuli"
if [ -d "$VOX" ]; then
    vox_sz=$(du -sh "$VOX" 2>/dev/null | cut -f1)
    vox_files=$(find "$VOX" -type f 2>/dev/null | wc -l)
    vox_parquet=$(find "$VOX" -name '*.parquet' 2>/dev/null | wc -l)
    vox_wav=$(find "$VOX" -name '*.wav' -o -name '*.mp3' 2>/dev/null | wc -l)
    echo "  大小: $vox_sz"
    echo "  总文件: $vox_files"
    echo "  Parquet: $vox_parquet"
    echo "  音频文件(wav/mp3): $vox_wav"
fi

# OpenWebText
echo ""
echo "--- OpenWebText ---"
OWT="$BASE/b_text/openwebtext"
if [ -d "$OWT" ]; then
    owt_sz=$(du -sh "$OWT" 2>/dev/null | cut -f1)
    owt_json=$(find "$OWT" -name '*.json' -o -name '*.json.gz' -o -name '*.jsonl' -o -name '*.jsonl.gz' 2>/dev/null | wc -l)
    echo "  大小: $owt_sz"
    echo "  JSON/JSONL文件: $owt_json"
fi

# Pile
echo ""
echo "--- PILE ---"
PILE="$BASE/b_text/pile"
if [ -d "$PILE" ]; then
    pile_sz=$(du -sh "$PILE" 2>/dev/null | cut -f1)
    pile_files=$(find "$PILE" -type f 2>/dev/null | wc -l)
    pile_jsonl=$(find "$PILE" -name '*.jsonl' -o -name '*.jsonl.gz' 2>/dev/null | wc -l)
    echo "  大小: $pile_sz"
    echo "  总文件: $pile_files"
    echo "  JSONL: $pile_jsonl"
fi

# CodeParrot-Clean
echo ""
echo "--- CodeParrot-Clean ---"
CPC="$BASE/c_code/codeparrot_clean"
if [ -d "$CPC" ]; then
    cpc_sz=$(du -sh "$CPC" 2>/dev/null | cut -f1)
    cpc_pq=$(find "$CPC" -name '*.parquet' 2>/dev/null | wc -l)
    echo "  大小: $cpc_sz"
    echo "  Parquet: $cpc_pq"
fi

# RedPajama
echo ""
echo "--- RedPajama ---"
RPJ="$BASE/b_text/redpajama"
if [ -d "$RPJ" ]; then
    rpj_sz=$(du -sh "$RPJ" 2>/dev/null | cut -f1)
    rpj_files=$(find "$RPJ" -type f 2>/dev/null | wc -l)
    echo "  大小: $rpj_sz"
    echo "  文件数: $rpj_files"
fi

# CommonVoice
echo ""
echo "--- CommonVoice 17 ---"
CV="$BASE/d_dialects/commonvoice"
if [ -d "$CV" ]; then
    cv_sz=$(du -sh "$CV" 2>/dev/null | cut -f1)
    cv_files=$(find "$CV" -type f 2>/dev/null | wc -l)
    cv_tsv=$(find "$CV" -name '*.tsv' 2>/dev/null | wc -l)
    echo "  大小: $cv_sz"
    echo "  文件: $cv_files"
    echo "  TSV: $cv_tsv"
fi
'''

out, _ = ssh(deep_cmd, t=90)
print(out)

# ===== 第四部分: 总量汇总 =====
print("\n[4/5] 最终汇总...")
summary_cmd = r'''
BASE="''' + BASE + r'''"

echo "============================================="
echo "  验证汇总报告"
echo "============================================="

echo ""
echo "[总量]"
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/
echo ""
echo "[raw/ 各目录]"
du -sh "$BASE"/*/ 2>/dev/null | sort -rh | awk '{printf "  %-35s %s\n", $2, $1}'
echo ""
echo "[磁盘]"
df -h NAS_VOLUME/ | tail -1

echo ""
echo "[问题汇总]"
TOTAL_ISSUES=0

INC=$(find "$BASE" -name '*.incomplete' 2>/dev/null | wc -l)
TOTAL_ISSUES=$((TOTAL_ISSUES+INC))

ZERO=$(find "$BASE" -type f -empty 2>/dev/null | wc -l)
TOTAL_ISSUES=$((TOTAL_ISSUES+ZERO))

TINY=$(find "$BASE" -type f -size -100c ! -name '*.json' ! -name '*.md' ! -name '.git*' 2>/dev/null | wc -l)
TOTAL_ISSUES=$((TOTAL_ISSUES+TINY))

EMPTY_DIR=0
for d in "$BASE"/*/*/; do
    [ -d "$d" ] || continue
    fc=$(find "$d" -maxdepth 1 -type f 2>/dev/null | wc -l)
    dc=$(find "$d" -maxdepth 1 -type d 2>/dev/null | wc -l)
    [ "$fc" -eq 0 ] && [ "$dc" -le 1 ] && EMPTY_DIR=$((EMPTY_DIR+1))
done
TOTAL_ISSUES=$((TOTAL_ISSUES+EMPTY_DIR))

echo "  .incomplete文件: $INC"
echo "  空文件(0字节): $ZERO"
echo "  可疑小文件:   $TINY"
echo "  空目录:       $EMPTY_DIR"
echo "  ──────────────────"
echo "  问题总计:     $TOTAL_ISSUES"

if [ "$TOTAL_ISSUES" -eq 0 ]; then
    echo ""
    echo "  ✅✅✅ 所有数据集验证通过! 无问题! ✅✅✅"
fi

echo "============================================="
'''

out, _ = ssh(summary_cmd, t=60)
print(out)
