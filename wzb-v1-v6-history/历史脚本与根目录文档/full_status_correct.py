import paramiko, time

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=30):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

print("=" * 80)
print("📊 全局统计")
print("=" * 80)
out, _ = run(r'''
RAW="NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

TOTAL=$(du -sh "$RAW" 2>/dev/null | awk '{print $1}')
echo "总大小: $TOTAL"

FILES=$(find "$RAW" -type f 2>/dev/null | wc -l)
echo "文件总数: $FILES"

PROCS=$(ps aux | grep -E '(hf download|curl|aria2c)' | grep -v grep | wc -l)
echo "活跃下载进程: $PROCS"
''')
print(out)

print("\n" + "=" * 80)
print("⏱️  实时下载速度 (磁盘写入)")
print("=" * 80)
out, _ = run(r'''
RAW="NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

SIZE1=$(find "$RAW" -type f -exec stat -c%s {} \; 2>/dev/null | awk '{s+=$1} END {printf "%.0f", s}')
sleep 5
SIZE2=$(find "$RAW" -type f -exec stat -c%s {} \; 2>/dev/null | awk '{s+=$1} END {printf "%.0f", s}')

DIFF=$((SIZE2 - SIZE1))
MBPS=$((DIFF / 5 / 1048576))
echo "当前速度: ~${MBPS} MB/s (5秒采样)"
echo "增长: +$((DIFF/1048576)) MB in 5s"
''')
print(out)

print("\n" + "=" * 80)
print("🎵 Phase-A: 音频数据集 (~900GB目标)")
print("=" * 80)
out, _ = run(r'''
RAW="NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

check_dir() {
    local dir="$1" name="$2"
    if [ ! -d "$dir" ]; then
        echo "  ❌ $name: 目录不存在"
        return
    fi
    SIZE=$(du -sh "$dir" 2>/dev/null | awk '{print $1}')
    FILES=$(find "$dir" -type f 2>/dev/null | wc -l)
    if [ "$FILES" -eq 0 ]; then
        echo "  🔴 $name: $SIZE (0 文件)"
    elif [ "$FILES" -lt 10 ]; then
        echo "  🟡 $name: $SIZE ($FILES 文件)"
    else
        echo "  ✅ $name: $SIZE ($FILES 文件)"
    fi
}

echo "[A1] LibriSpeech/LibriTTS:"
check_dir "$RAW/phase_a_audio/librispeech" "LibriSpeech"
check_dir "$RAW/phase_a_audio/libritts" "LibriTTS"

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
check_dir "$RAW/a_a1_en_dialogue" "英文对话"
check_dir "$RAW/phase_a_audio/voxforge" "VoxForge"
check_dir "$RAW/phase_a_audio/bengali" "Bengali"
''')
print(out)

print("\n" + "=" * 80)
print("📝 Phase-B: 长文本数据集 (~600GB目标)")
print("=" * 80)
out, _ = run(r'''
RAW="NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

check_dir() {
    local dir="$1" name="$2"
    if [ ! -d "$dir" ]; then
        echo "  ❌ $name: 目录不存在"
        return
    fi
    SIZE=$(du -sh "$dir" 2>/dev/null | awk '{print $1}')
    FILES=$(find "$dir" -type f 2>/dev/null | wc -l)
    if [ "$FILES" -eq 0 ]; then
        echo "  🔴 $name: $SIZE (0 文件)"
    elif [ "$FILES" -lt 10 ]; then
        echo "  🟡 $name: $SIZE ($FILES 文件)"
    else
        echo "  ✅ $name: $SIZE ($FILES 文件)"
    fi
}

echo "[B1] Wikipedia:"
WIKI_DIR="$RAW/b_text/wikipedia"
if [ -d "$WIKI_DIR" ]; then
    WIKI_SIZE=$(du -sh "$WIKI_DIR" 2>/dev/null | awk '{print $1}')
    WIKI_COUNT=$(ls -1 "$WIKI_DIR" 2>/dev/null | grep -v total | wc -l)
    WIKI_FILES=$(find "$WIKI_DIR" -type f 2>/dev/null | wc -l)
    echo "  Wikipedia: $WIKI_SIZE ($WIKI_COUNT 语言目录, $WIKI_FILES 文件)"
    
    echo "  Top 10 语言 (按大小):"
    du -sh "$WIKI_DIR"/* 2>/dev/null | sort -rh | head -10 | while read size dir; do
        lang=$(basename "$dir")
        files=$(find "$dir" -type f 2>/dev/null | wc -l)
        printf "    %-12s %8s (%3d files)\n" "${lang}:" "$size" "$files"
    done
fi

echo ""
echo "[B2] C4:"
check_dir "$RAW/b_text/c4" "C4 (整体)"
check_dir "$RAW/b_text/c4/en.noblocklist" "C4 English"

echo ""
echo "[B3] HPLT/WikiText/arXiv:"
check_dir "$RAW/b_text/hplt_3.0" "HPLT 3.0"
check_dir "$RAW/b_text/wikitext103" "WikiText-103"
check_dir "$RAW/phase_b_text" "Phase B Text (旧路径)"

echo ""
echo "[B4] Common Corpus:"
check_dir "$RAW/b_text/common_corpus" "Common Corpus"
''')
print(out)

print("\n" + "=" * 80)
print("💻 Phase-C: 代码数据集 (~350GB目标)")
print("=" * 80)
out, _ = run(r'''
RAW="NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

check_dir() {
    local dir="$1" name="$2"
    if [ ! -d "$dir" ]; then
        echo "  ❌ $name: 目录不存在"
        return
    fi
    SIZE=$(du -sh "$dir" 2>/dev/null | awk '{print $1}')
    FILES=$(find "$dir" -type f 2>/dev/null | wc -l)
    if [ "$FILES" -eq 0 ]; then
        echo "  🔴 $name: $SIZE (0 文件)"
    elif [ "$FILES" -lt 10 ]; then
        echo "  🟡 $name: $SIZE ($FILES 文件)"
    else
        echo "  ✅ $name: $SIZE ($FILES 文件)"
    fi
}

echo "[C1] The Stack v1:"
STACK_DIRS=$(ls -1d "$RAW/c_code/the_stack"* 2>/dev/null)
if [ -n "$STACK_DIRS" ]; then
    for d in $STACK_DIRS; do
        name=$(basename "$d")
        size=$(du -sh "$d" 2>/dev/null | awk '{print $1}')
        files=$(find "$d" -type f 2>/dev/null | wc -l)
        subdirs=$(ls -1d "$d"/*/ 2>/dev/null | wc -l)
        echo "  ✅ $name: $size ($subdirs 子目录, $files 数据文件)"
    done
else
    echo "  ❌ The Stack v1: 未找到目录"
fi

echo ""
echo "[C2] RefineCode/CodeAlpaca:"
check_dir "$RAW/c_code/refinecode_fix" "RefineCode (修正)"
check_dir "$RAW/c_code/codealpaca_fix" "CodeAlpaca (修正)"

echo ""
echo "[C3] CodeParrot/HumanEval/APPS:"
check_dir "$RAW/c_code/codeparrot" "CodeParrot"
check_dir "$RAW/c_code/humuneval" "HumanEval"
check_dir "$RAW/c_code/apps" "APPS Test"
check_dir "$RAW/phase_c_code" "Phase C Code (旧路径)"
''')
print(out)

print("\n" + "=" * 80)
print("🗣️ Phase-D: 方言数据集 (~150GB目标)")
print("=" * 80)
out, _ = run(r'''
RAW="NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

check_dir() {
    local dir="$1" name="$2"
    if [ ! -d "$dir" ]; then
        echo "  ❌ $name: 目录不存在"
        return
    fi
    SIZE=$(du -sh "$dir" 2>/dev/null | awk '{print $1}')
    FILES=$(find "$dir" -type f 2>/dev/null | wc -l)
    if [ "$FILES" -eq 0 ]; then
        echo "  🔴 $name: $SIZE (0 文件)"
    elif [ "$FILES" -lt 10 ]; then
        echo "  🟡 $name: $SIZE ($FILES 文件)"
    else
        echo "  ✅ $name: $SIZE ($FILES 文件)"
    fi
}

echo "[D1] 粤语:"
check_dir "$RAW/d_dialects/cantonese_asr_fix" "CantoneseASR (修正)"

echo ""
echo "[D2] 四川话:"
check_dir "$RAW/d_dialects/sichuan" "四川话(WenetChuan)"

echo ""
echo "[D3] FLEURS/CommonVoice:"
check_dir "$RAW/d_dialects/fleurs" "FLEURS (方言版)"
check_dir "$RAW/d_dialects/commonvoice" "CommonVoice 17.0"
check_dir "$RAW/phase_d_dialect" "Phase D Dialect (旧路径)"
''')
print(out)

print("\n" + "=" * 80)
print("🔄 活跃下载进程详情")
print("=" * 80)
out, _ = run(r'''
echo "=== HF download 进程 (前15个) ==="
ps aux | grep 'hf download' | grep -v grep | head -15 | awk '{printf "  PID=%-8s CPU=%-5.1f%% MEM=%-5.1f%%\n",$2,$3,$4}'

echo ""
echo "总HF进程数: $(ps aux | grep 'hf download' | grep -v grep | wc -l)"

echo ""
echo "=== 最近日志 (最后15行) ==="
tail -15 NAS_VOLUME/科研素材/v42_infinite_dataset/logs/aria2_v15b_hf.log 2>/dev/null || tail -15 NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/*.log 2>/dev/null | tail -15 || echo "  (无日志文件)"
''')
print(out)

client.close()
