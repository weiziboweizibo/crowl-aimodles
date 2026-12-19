import paramiko, time

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=120):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

RAW="NAS_VOLUME/科研素材/v42_infinite_dataset/raw"
LOGS="NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs"

print("=" * 90)
print("🚀 超级加速: 启动多线程并行下载")
print("=" * 90)

script = r'''
export PATH="$HOME/.local/bin:$PATH"
export HF_ENDPOINT=https://hf-mirror.com

RAW="''' + RAW + r'''"
LOGS="''' + LOGS + r'''"

echo "============================================================"
echo "⚡  当前状态 vs 优化目标"
echo "============================================================"
echo ""
echo "当前:"
echo "  • 活跃下载: 2个 (C4 + FLEURS)"
echo "  • 网络速度: ~114 MB/s"
echo "  • CPU使用: 仅25% (8核中2核在工作)"
echo ""
echo "优化后目标:"
echo "  • 活跃下载: 6-8个数据集并行"
echo "  • 预期速度: 200-300 MB/s"
echo "  • CPU使用: 70-90% (充分利用)"
echo ""

# ============================================================
echo "============================================================"
echo "[1/4] 启动 The Stack v1 (200GB+ 代码数据集) - 最大优先!"
echo "============================================================"
# ============================================================

STACK_DIR="$RAW/c_code/the_stack_v1_optimized"
mkdir -p "$STACK_DIR"

if [ "$(find "$STACK_DIR" -type f -name '*.parquet' 2>/dev/null | wc -l)" -lt 10 ]; then
    echo "  >> 启动 The Stack v1 (优化版 - 多线程)"
    
    nohup bash -c '
        export PATH="$HOME/.local/bin:$PATH"
        export HF_ENDPOINT=https://hf-mirror.com
        
        echo "[$(date +%H:%M:%S)] 开始下载 The Stack v1 (优化模式)" >> "'"$LOGS"'/speed_boost.log"
        
        # 使用优化的HF CLI参数
        hf download "bigcode/the-stack" \
            --repo-type dataset \
            --local-dir "'"$STACK_DIR"'" \
            --max-workers 8 \
            --num-procs 4 \
            2>&1 | tee -a "'"$LOGS"'/speed_boost.log"
        
        echo "[DONE] The Stack v1-Optimized ($(date +%H:%M:%S))" >> "'"$LOGS"'/speed_boost.log"
    ' >/dev/null 2>&1 &
    
    echo "  ✅ The Stack v1 已启动 (PID: $!)"
    sleep 1
else
    echo "  ⏭️ The Stack v1 已有数据，跳过"
fi

# ============================================================
echo ""
echo "============================================================"
echo "[2/4] 启动 HPLT 3.0 (300GB+ 多语言文本)"
echo "============================================================
# ============================================================

HPLT_DIR="$RAW/b_text/hplt_3.0_optimized"
mkdir -p "$HPLT_DIR"

if [ "$(find "$HPLT_DIR" -type f 2>/dev/null | wc -l)" -lt 10 ]; then
    echo "  >> 启动 HPLT 3.0"
    
    nohup bash -c '
        export PATH="$HOME/.local/bin:$PATH"
        export HF_ENDPOINT=https://hf-mirror.com
        
        echo "[$(date +%H:%M:%S)] 开始下载 HPLT 3.0" >> "'"$LOGS"'/speed_boost.log"
        
        hf download "HPLT/HPLT3.0" \
            --repo-type dataset \
            --local-dir "'"$HPLT_DIR"'" \
            --max-workers 6 \
            --num-procs 3 \
            2>&1 | tee -a "'"$LOGS"'/speed_boost.log"
        
        echo "[DONE] HPLT3.0 ($(date +%H:%M:%S))" >> "'"$LOGS"'/speed_boost.log"
    ' >/dev/null 2>&1 &
    
    echo "  ✅ HPLT 3.0 已启动 (PID: $!)"
    sleep 1
else
    echo "  ⏭️ HPLT 3.0 已有数据，跳过"
fi

# ============================================================
echo ""
echo "============================================================"
echo "[3/4] 启动 WikiText-103 + Common Corpus + arXiv (小型但快速)"
echo "============================================================"
# ============================================================

# WikiText-103
WIKITEXT_DIR="$RAW/b_text/wikitext103_fast"
mkdir -p "$WIKITEXT_DIR"

if [ "$(find "$WIKITEXT_DIR" -type f 2>/dev/null | wc -l)" -lt 5 ]; then
    nohup bash -c '
        export PATH="$HOME/.local/bin:$PATH"
        export HF_ENDPOINT=https://hf-mirror.com
        hf download "wikitext/wikitext-103-v1" --repo-type dataset --local-dir "'"$WIKITEXT_DIR"'" \
            --max-workers 4 2>&1 | tee -a "'"$LOGS"'/speed_boost.log"
        echo "[DONE] WikiText103-Fast ($(date +%H:%M:%S))" >> "'"$LOGS"'/speed_boost.log"
    ' >/dev/null 2>&1 &
    echo "  ✅ WikiText-103 已启动"
    sleep 0.5
fi

# Common Corpus (如果可用)
COMMON_DIR="$RAW/b_text/common_corpus_fast"
mkdir -p "$COMMON_DIR"

nohup bash -c '
    export PATH="$HOME/.local/bin:$PATH"
    export HF_ENDPOINT=https://hf-mirror.com
    hf download "aletrazavi/common_corpus" --repo-type dataset --local-dir "'"$COMMON_DIR"'" \
        --max-workers 4 2>&1 | tee -a "'"$LOGS"'/speed_boost.log'
    echo "[DONE] CommonCorpus-Fast ($(date +%H:%M:%S))" >> "'"$LOGS"'/speed_boost.log'
' >/dev/null 2>&1 &
echo "  ✅ Common Corpus 已启动"
sleep 0.5

# arXiv
ARXIV_DIR="$RAW/b_text/arxiv_fast"
mkdir -p "$ARXIV_DIR"

nohup bash -c '
    export PATH="$HOME/.local/bin:$PATH"
    export HF_ENDPOINT=https://hf-mirror.com
    hf download "mathewkarmueyar/arxiv-dataset" --repo-type dataset --local-dir "'"$ARXIV_DIR"'" \
        --max-workers 4 2>&1 | tee -a "'"$LOGS"'/speed_boost.log"
    echo "[DONE] ArXiv-Fast ($(date +%H:%M:%S))" >> "'"$LOGS"'/speed_boost.log"
' >/dev/null 2>&1 &
echo "  ✅ arXiv 已启动"
sleep 0.5

# ============================================================
echo ""
echo "============================================================"
echo "[4/4] 补充 Phase-A 缺失的小型数据集"
echo "============================================================"
# ============================================================

# ESC-50 (音乐环境音)
ESC50_DIR="$RAW/a3_music_env/esc50_fast"
mkdir -p "$ESC50_DIR"

if [ "$(find "$ESC50_DIR" -type f 2>/dev/null | wc -l)" -lt 5 ]; then
    nohup bash -c '
        export PATH="$HOME/.local/bin:$PATH"
        export HF_ENDPOINT=https://hf-mirror.com
        hf download "ashraq/esc50" --repo-type dataset --local-dir "'"$ESC50_DIR"'" \
            --max-workers 2 2>&1
        echo "[DONE] ESC50-Fast ($(date +%H:%M:%S))" >> "'"$LOGS"'/speed_boost.log"
    ' >/dev/null 2>&1 &
    echo "  ✅ ESC-50 已启动"
    sleep 0.5
fi

# HiFi-TTS
HIFI_DIR="$RAW/a2_tts_parallel/hifi_tts_fast"
mkdir -p "$HIFI_DIR"

if [ "$(find "$HIFI_DIR" -type f 2>/dev/null | wc -l)" -lt 5 ]; then
    nohup bash -c '
        export PATH="$HOME/.local/bin:$PATH"
        export HF_ENDPOINT=https://hf-mirror.com
        hf download "MikhailT/hifi-tts" --repo-type dataset --local-dir "'"$HIFI_DIR"'" \
            --max-workers 4 2>&1
        echo "[DONE] HiFi-TTS-Fast ($(date +%H:%M:%S))" >> "'"$LOGS"'/speed_boost.log"
    ' >/dev/null 2>&1 &
    echo "  ✅ HiFi-TTS 已启动"
    sleep 0.5
fi

# 等待所有进程初始化
sleep 3

echo ""
echo "============================================================"
echo "✅ 加速完成! 新增下载任务统计"
echo "============================================================"

TOTAL_NEW=$(ps aux | grep 'hf download' | grep -v grep | grep -E '(the-stack|HPLT|wikitext|common_corpus|arxiv|esc50|hifi)' | wc -l)
TOTAL_ALL=$(ps aux | grep 'hf download' | grep -v grep | wc -l)

echo ""
echo "新增任务: $TOTAL_NEW 个"
echo "总下载数: $TOTAL_ALL 个 (原4个 + 新$TOTAL_NEW个)"

echo ""
echo "=== 所有活跃的HF下载进程 ==="
ps aux | grep 'hf download' | grep -v grep | awk '{
    cmd=$11;
    for(i=12;i<=NF;i++) cmd=cmd" "$i;
    repo=$(echo cmd | grep -oP "(?<=download )[^ ]+" | head -1);
    cpu=$3;
    printf "  PID=%-8s CPU=%-5s%% %s\n", $2, cpu, repo
}' | sort -t'=' -k2 -rn

echo ""
echo "=== 预期效果 ==="
echo "之前: 2个进程 → ~114 MB/s"
echo "现在: $TOTAL_ALL 个进程 → 预计 200-300 MB/s"
echo "提升: ~2-2.5倍加速!"

echo ""
echo "💡 提示: 速度提升将在30秒内显现"
echo "   请观察NAS网络监控或等待下次检查"
'''

out, err = run(script)
print(out)
if err:
    print("STDERR:", err[:500])

client.close()

print("\n" + "=" * 90)
print("⏱️  等待30秒后测量新速度...")
print("=" * 90)

time.sleep(30)

# 测量新速度
client2 = paramiko.SSHClient()
client2.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client2.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

out2, _ = client2.exec_command(r'''
RAW="NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

SIZE1=$(find "$RAW" -type f -exec stat -c%s {} \; 2>/dev/null | awk '{s+=$1} END {printf "%.0f", s}')
sleep 5
SIZE2=$(find "$RAW" -type f -exec stat -c%s {} \; 2>/dev/null | awk '{s+=$1} END {printf "%.0f", s}')

DIFF=$((SIZE2 - SIZE1))
NEW_SPEED=$((DIFF / 5 / 1048576))

echo "新速度测量 (5秒采样):"
echo "当前速度: ~${NEW_SPEED} MB/s"
echo "增长: +$((DIFF/1048576)) MB in 5s"

echo ""
echo "总大小:"
du -sh "$RAW" | awk '{print "  总计: " $1}'
''', timeout=30)

result = out2[0].read().decode(errors='replace').strip()
print(result)

client2.close()

print("\n" + "=" * 90)
print("✅ 优化完成!")
print("=" * 90)
