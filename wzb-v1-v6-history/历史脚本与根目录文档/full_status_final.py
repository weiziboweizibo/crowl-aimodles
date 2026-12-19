import paramiko, time

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=60):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

print("=" * 90)
print("📊 全局统计")
print("=" * 90)

out, _ = run(r'''
RAW="NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

TOTAL=$(du -sh "$RAW" 2>/dev/null | awk '{print $1}')
echo "💾 总大小: $TOTAL"

FILES=$(find "$RAW" -type f 2>/dev/null | wc -l)
echo "📁 文件总数: $FILES"

PROCS=$(ps aux | grep -E '(hf download|aria2c|curl)' | grep -v grep | wc -l)
echo "⚡ 活跃下载进程: $PROCS"
''')
print(out)

print("\n" + "=" * 90)
print("⏱️  实时下载速度 (磁盘写入速度)")
print("=" * 90)

out, _ = run(r'''
RAW="NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

SIZE1=$(find "$RAW" -type f -exec stat -c%s {} \; 2>/dev/null | awk '{s+=$1} END {printf "%.0f", s}')
sleep 5
SIZE2=$(find "$RAW" -type f -exec stat -c%s {} \; 2>/dev/null | awk '{s+=$1} END {printf "%.0f", s}')

DIFF=$((SIZE2 - SIZE1))
MBPS=$((DIFF / 5 / 1048576))
GB_TOTAL=$(echo "scale=2; $SIZE2 / 1073741824" | bc)

echo "当前速度: ~${MBPS} MB/s (5秒采样)"
echo "增长: +$((DIFF/1048576)) MB in 5s"
echo "总数据量: ${GB_TOTAL} GB"
''')
print(out)

print("\n" + "=" * 90)
print("🎵 Phase-A: 音频数据集 (目标 ~900GB)")
print("=" * 90)

out, _ = run(r'''
RAW="NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

check_dir() {
    local dir="$1" name="$2"
    if [ ! -d "$dir" ]; then
        printf "  ❌ %-35s 目录不存在\n" "$name"
        return
    fi
    SIZE=$(du -sh "$dir" 2>/dev/null | awk '{print $1}')
    FILES=$(find "$dir" -type f 2>/dev/null | wc -l)
    if [ "$FILES" -eq 0 ]; then
        printf "  🔴 %-35s %8s (0 文件)\n" "$name" "$SIZE"
    elif [ "$FILES" -lt 10 ]; then
        printf "  🟡 %-35s %8s (%d 文件)\n" "$name" "$SIZE" "$FILES"
    else
        printf "  ✅ %-35s %8s (%d 文件)\n" "$name" "$SIZE" "$FILES"
    fi
}

echo "[A1] 核心英语语音:"
check_dir "$RAW/phase_a_audio/librispeech" "LibriSpeech"
check_dir "$RAW/phase_a_audio/libritts" "LibriTTS"
check_dir "$RAW/a_a1_en_dialogue" "英文对话(整体)"

echo ""
echo "[A2] 中文语音:"
check_dir "$RAW/a_a1_zh_dialogue" "中文对话(整体)"
check_dir "$RAW/a2_tts_parallel" "TTS Parallel"

echo ""
echo "[A3] 音乐/环境音:"
check_dir "$RAW/a3_music_env" "音乐/环境音"
check_dir "$RAW/a3_music_env/esc50" "ESC-50"

echo ""
echo "[A4] 多语言语音:"
check_dir "$RAW/a_a1_multi_dialogue" "多语言对话(整体)"
check_dir "$RAW/phase_a_audio/voxforge" "VoxForge"
check_dir "$RAW/phase_a_audio/bengali" "Bengali"
''')
print(out)

print("\n" + "=" * 90)
print("📝 Phase-B: 长文本数据集 (目标 ~600GB)")
print("=" * 90)

out, _ = run(r'''
RAW="NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

check_dir() {
    local dir="$1" name="$2"
    if [ ! -d "$dir" ]; then
        printf "  ❌ %-35s 目录不存在\n" "$name"
        return
    fi
    SIZE=$(du -sh "$dir" 2>/dev/null | awk '{print $1}')
    FILES=$(find "$dir" -type f 2>/dev/null | wc -l)
    if [ "$FILES" -eq 0 ]; then
        printf "  🔴 %-35s %8s (0 文件)\n" "$name" "$SIZE"
    elif [ "$FILES" -lt 10 ]; then
        printf "  🟡 %-35s %8s (%d 文件)\n" "$name" "$SIZE" "$FILES"
    else
        printf "  ✅ %-35s %8s (%d 文件)\n" "$name" "$SIZE" "$FILES"
    fi
}

echo "[B1] Wikipedia 多语言百科:"
WIKI_DIR="$RAW/b_text/wikipedia"
if [ -d "$WIKI_DIR" ] && [ "$(ls -A $WIKI_DIR 2>/dev/null)" ]; then
    WIKI_SIZE=$(du -sh "$WIKI_DIR" 2>/dev/null | awk '{print $1}')
    WIKI_LANGS=$(ls -1d "$WIKI_DIR"/*/ 2>/dev/null | wc -l)
    WIKI_FILES=$(find "$WIKI_DIR" -type f 2>/dev/null | wc -l)
    printf "  ✅ %-35s %8s (%d 语言, %d 文件)\n" "Wikipedia" "$WIKI_SIZE" "$WIKI_LANGS" "$WIKI_FILES"
    
    echo "   Top 10 语言 (按大小):"
    du -sh "$WIKI_DIR"/* 2>/dev/null | sort -rh | head -10 | while read size dir; do
        lang=$(basename "$dir")
        files=$(find "$dir" -type f 2>/dev/null | wc -l)
        printf "     • %-12s %8s (%3d files)\n" "${lang}:" "$size" "$files"
    done
else
    echo "  🔴 Wikipedia: 未找到或为空"
fi

echo ""
echo "[B2] C4 数据集:"
check_dir "$RAW/b_text/c4" "C4 (整体)"
check_dir "$RAW/b_text/c4/en.noblocklist" "C4 English (去阻塞)"

echo ""
echo "[B3] 其他文本数据集:"
check_dir "$RAW/b_text/hplt_3.0" "HPLT 3.0"
check_dir "$RAW/b_text/wikitext103" "WikiText-103"
check_dir "$RAW/phase_b_text" "Phase B Text (旧路径)"
check_dir "$RAW/b_text/common_corpus" "Common Corpus"
check_dir "$RAW/b_text/arxiv" "arXiv"
''')
print(out)

print("\n" + "=" * 90)
print("💻 Phase-C: 代码数据集 (目标 ~350GB)")
print("=" * 90)

out, _ = run(r'''
RAW="NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

check_dir() {
    local dir="$1" name="$2"
    if [ ! -d "$dir" ]; then
        printf "  ❌ %-38s 目录不存在\n" "$name"
        return
    fi
    SIZE=$(du -sh "$dir" 2>/dev/null | awk '{print $1}')
    FILES=$(find "$dir" -type f 2>/dev/null | wc -l)
    if [ "$FILES" -eq 0 ]; then
        printf "  🔴 %-38s %8s (0 文件)\n" "$name" "$SIZE"
    elif [ "$FILES" -lt 10 ]; then
        printf "  🟡 %-38s %8s (%d 文件)\n" "$name" "$SIZE" "$FILES"
    else
        printf "  ✅ %-38s %8s (%d 文件)\n" "$name" "$SIZE" "$FILES"
    fi
}

echo "[C1] The Stack v1 (代码大模型训练):"
for stack_dir in "$RAW/c_code/the_stack_v1" "$RAW/c_code/the_stack_v2"; do
    if [ -d "$stack_dir" ]; then
        name=$(basename "$stack_dir")
        size=$(du -sh "$stack_dir" 2>/dev/null | awk '{print $1}')
        subdirs=$(ls -1d "$stack_dir"/*/ 2>/dev/null | wc -l)
        data_files=$(find "$stack_dir" -maxdepth 3 -type f \( -name "*.parquet" -o -name "*.jsonl" -o -name "*.gz" \) 2>/dev/null | wc -l)
        if [ "$data_files" -gt 0 ]; then
            printf "  ✅ %-38s %8s (%d 子目录, %d 数据文件)\n" "$name" "$size" "$subdirs" "$data_files"
        elif [ "$subdirs" -gt 0 ]; then
            printf "  🟡 %-38s %8s (%d 子目录, 无数据文件)\n" "$name" "$size" "$subdirs"
        else
            printf "  🔴 %-38s %8s (空)\n" "$name" "$size"
        fi
    fi
done

echo ""
echo "[C2] RefineCode / CodeAlpaca (代码修正/指令):"
check_dir "$RAW/c_code/refinecode_fix" "RefineCode (修正版)"
check_dir "$RAW/c_code/codealpaca_fix" "CodeAlpaca (修正版)"

echo ""
echo "[C3] CodeParrot / HumanEval / APPS (代码benchmark):"
check_dir "$RAW/c_code/codeparrot_clean" "CodeParrot Clean ✨新"
check_dir "$RAW/c_code/humaneval_github" "HumanEval (GitHub) ✨新"
check_dir "$RAW/c_code/apps_github" "APPS (Berkeley) ✨新"
check_dir "$RAW/c_code/humuneval" "HumanEval (旧路径)"

echo ""
echo "[C4] Phase C Code (旧路径):"
check_dir "$RAW/phase_c_code" "Phase C Code (旧)"
''')
print(out)

print("\n" + "=" * 90)
print("🗣️ Phase-D: 方言数据集 (目标 ~150GB)")
print("=" * 90)

out, _ = run(r'''
RAW="NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

check_dir() {
    local dir="$1" name="$2"
    if [ ! -d "$dir" ]; then
        printf "  ❌ %-38s 目录不存在\n" "$name"
        return
    fi
    SIZE=$(du -sh "$dir" 2>/dev/null | awk '{print $1}')
    FILES=$(find "$dir" -type f 2>/dev/null | wc -l)
    if [ "$FILES" -eq 0 ]; then
        printf "  🔴 %-38s %8s (0 文件)\n" "$name" "$SIZE"
    elif [ "$FILES" -lt 10 ]; then
        printf "  🟡 %-38s %8s (%d 文件)\n" "$name" "$SIZE" "$FILES"
    else
        printf "  ✅ %-38s %8s (%d 文件)\n" "$name" "$SIZE" "$FILES"
    fi
}

echo "[D1] 粤语 ASR:"
check_dir "$RAW/d_dialects/cantonese_asr_fix" "CantoneseASR (需审批❌)"

echo ""
echo "[D2] 四川话:"
check_dir "$RAW/d_dialects/sichuan" "四川话 WenetChuan"

echo ""
echo "[D3] FLEURS / CommonVoice (多语言方言):"
check_dir "$RAW/d_dialects/fleurs" "FLEURS (127语言方言) 🌟"
check_dir "$RAW/d_dialects/commonvoice" "Common Voice 17.0 (含粤语) ✨新"

echo ""
echo "[D4] Phase D Dialect (旧路径):"
check_dir "$RAW/phase_d_dialect" "Phase D Dialect (旧)"
''')
print(out)

print("\n" + "=" * 90)
print("🔄 活跃下载进程详情")
print("=" * 90)

out, _ = run(r'''
echo "=== HF Download 进程 ==="
HF_PROCS=$(ps aux | grep 'hf download' | grep -v grep | wc -l)
echo "总数: $HF_PROCS 个"

if [ "$HF_PROCS" -gt 0 ]; then
    echo ""
    ps aux | grep 'hf download' | grep -v grep | head -15 | while read line; do
        pid=$(echo "$line" | awk '{print $2}')
        cpu=$(echo "$line" | awk '{print $3}')
        cmd=$(echo "$line" | sed 's/.*hf download/hf download/' | cut -c1-80)
        printf "  PID=%-8s CPU=%-6s%% %s\n" "$pid" "$cpu%" "$cmd"
    done
fi

echo ""
echo "=== aria2c 进程 ==="
ARIA_PROCS=$(ps aux | grep aria2c | grep -v grep | wc -l)
echo "总数: $ARIA_PROCS 个"

if [ "$ARIA_PROCS" -gt 0 ]; then
    ps aux | grep aria2c | grep -v grep | head -5 | while read line; do
        pid=$(echo "$line" | awk '{print $2}')
        cpu=$(echo "$line" | awk '{print $3}')
        printf "  PID=%-8s CPU=%-6s%%\n" "$pid" "$cpu%"
    done
fi

echo ""
echo "=== 最近日志 (最后20行) ==="
LOGDIR="NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs"
LATEST_LOG=$(ls -t "$LOGDIR"/*.log 2>/dev/null | head -1)
if [ -n "$LATEST_LOG" ]; then
    echo "日志文件: $(basename $LATEST_LOG)"
    tail -20 "$LATEST_LOG" 2>/dev/null | sed 's/^/  /'
else
    echo "  (无日志文件)"
fi
''')
print(out)

client.close()
