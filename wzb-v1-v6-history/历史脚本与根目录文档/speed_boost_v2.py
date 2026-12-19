import paramiko, time

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=60):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

RAW="NAS_VOLUME/科研素材/v42_infinite_dataset/raw"
LOGS="NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs"

print("=" * 90)
print("🚀 超级加速: 启动多线程并行下载 (优化版)")
print("=" * 90)

# 启动The Stack v1
out1, _ = run(f'''
export PATH="$HOME/.local/bin:$PATH"
export HF_ENDPOINT=https://hf-mirror.com

STACK_DIR="{RAW}/c_code/the_stack_v1_boost"
mkdir -p "$STACK_DIR"

if [ "$(find "$STACK_DIR" -type f -name '*.parquet' 2>/dev/null | wc -l)" -lt 10 ]; then
    echo ">> 启动 The Stack v1 (8线程优化)"
    
    nohup bash -c '
        export PATH="$HOME/.local/bin:$PATH"
        export HF_ENDPOINT=https://hf-mirror.com
        hf download "bigcode/the-stack" --repo-type dataset --local-dir "$STACK_DIR" --max-workers 8 --num-procs 4 2>&1
        echo "[DONE] The-Stack-v1-Boost" >> "{LOGS}/speed_boost.log"
    ' >/dev/null 2>&1 &
    
    echo "✅ The Stack v1 已启动 (PID: $!)"
else
    echo "⏭️ The Stack v1 已有数据"
fi
''')
print("[1/6] " + out1.split('\n')[-1] if out1 else "完成")

# 启动HPLT 3.0
out2, _ = run(f'''
export PATH="$HOME/.local/bin:$PATH"
export HF_ENDPOINT=https://hf-mirror.com

HPLT_DIR="{RAW}/b_text/hplt_3.0_boost"
mkdir -p "$HPLT_DIR"

if [ "$(find "$HPLT_DIR" -type f 2>/dev/null | wc -l)" -lt 10 ]; then
    nohup bash -c '
        export PATH="$HOME/.local/bin:$PATH"
        export HF_ENDPOINT=https://hf-mirror.com
        hf download "HPLT/HPLT3.0" --repo-type dataset --local-dir "$HPLT_DIR" --max-workers 6 --num-procs 3 2>&1
        echo "[DONE] HPLT3.0-Boost" >> "{LOGS}/speed_boost.log"
    ' >/dev/null 2>&1 &
    echo "✅ HPLT 3.0 已启动 (PID: $!)"
else
    echo "⏭️ HPLT 3.0 已有数据"
fi
''')
print("[2/6] " + out2.split('\n')[-1] if out2 else "完成")

# WikiText-103
out3, _ = run(f'''
export PATH="$HOME/.local/bin:$PATH"
export HF_ENDPOINT=https://hf-mirror.com

WIKI_DIR="{RAW}/b_text/wikitext103_boost"
mkdir -p "$WIKI_DIR"

nohup bash -c '
    export PATH="$HOME/.local/bin:$PATH"
    export HF_ENDPOINT=https://hf-mirror.com
    hf download "wikitext/wikitext-103-v1" --repo-type dataset --local-dir "$WIKI_DIR" --max-workers 4 2>&1
    echo "[DONE] WikiText103-Boost" >> "{LOGS}/speed_boost.log"
' >/dev/null 2>&1 &
echo "✅ WikiText-103 已启动"
''')
print("[3/6] " + out3.split('\n')[0] if out3 else "完成")

# arXiv
out4, _ = run(f'''
export PATH="$HOME/.local/bin:$PATH"
export HF_ENDPOINT=https://hf-mirror.com

ARXIV_DIR="{RAW}/b_text/arxiv_boost"
mkdir -p "$ARXIV_DIR"

nohup bash -c '
    export PATH="$HOME/.local/bin:$PATH"
    export HF_ENDPOINT=https://hf-mirror.com
    hf download "mathewkarmueyar/arxiv-dataset" --repo-type dataset --local-dir "$ARXIV_DIR" --max-workers 4 2>&1
    echo "[DONE] ArXiv-Boost" >> "{LOGS}/speed_boost.log"
' >/dev/null 2>&1 &
echo "✅ arXiv 已启动"
''')
print("[4/6] " + out4.split('\n')[0] if out4 else "完成")

# ESC-50
out5, _ = run(f'''
export PATH="$HOME/.local/bin:$PATH"
export HF_ENDPOINT=https://hf-mirror.com

ESC50_DIR="{RAW}/a3_music_env/esc50_boost"
mkdir -p "$ESC50_DIR"

if [ "$(find "$ESC50_DIR" -type f 2>/dev/null | wc -l)" -lt 5 ]; then
    nohup bash -c '
        export PATH="$HOME/.local/bin:$PATH"
        export HF_ENDPOINT=https://hf-mirror.com
        hf download "ashraq/esc50" --repo-type dataset --local-dir "$ESC50_DIR" --max-workers 2 2>&1
        echo "[DONE] ESC50-Boost" >> "{LOGS}/speed_boost.log"
    ' >/dev/null 2>&1 &
    echo "✅ ESC-50 已启动"
else
    echo "⏭️ ESC-50 已有数据"
fi
''')
print("[5/6] " + out5.split('\n')[-1] if out5 else "完成")

# HiFi-TTS
out6, _ = run(f'''
export PATH="$HOME/.local/bin:$PATH"
export HF_ENDPOINT=https://hf-mirror.com

HIFI_DIR="{RAW}/a2_tts_parallel/hifi_tts_boost"
mkdir -p "$HIFI_DIR"

if [ "$(find "$HIFI_DIR" -type f 2>/dev/null | wc -l)" -lt 5 ]; then
    nohup bash -c '
        export PATH="$HOME/.local/bin:$PATH"
        export HF_ENDPOINT=https://hf-mirror.com
        hf download "MikhailT/hifi-tts" --repo-type dataset --local-dir "$HIFI_DIR" --max-workers 4 2>&1
        echo "[DONE] HiFi-TTS-Boost" >> "{LOGS}/speed_boost.log"
    ' >/dev/null 2>&1 &
    echo "✅ HiFi-TTS 已启动"
else
    echo "⏭️ HiFi-TTS 已有数据"
fi
''')
print("[6/6] " + out6.split('\n')[-1] if out6 else "完成")

# 等待初始化
time.sleep(5)

# 统计新进程数
out_stats, _ = run(r'''
export PATH="$HOME/.local/bin:$PATH"

echo "=== 加速后进程统计 ==="
TOTAL=$(ps aux | grep 'hf download' | grep -v grep | wc -l)
NEW=$(ps aux | grep 'hf download' | grep -v grep | grep -E '(the-stack|HPLT|wikitext|arxiv|esc50|hifi)' | wc -l)

echo "总HF下载进程: $TOTAL 个"
echo "新增加速进程: $NEW 个"
echo ""
echo "=== 所有活跃进程 ==="
ps aux | grep 'hf download' | grep -v grep | awk '{
    cmd=$11;
    for(i=12;i<=NF;i++) cmd=cmd" "$i;
    repo=$(echo cmd | grep -oP "(?<=download )[^ ]+" | head -1);
    cpu=$3;
    printf "  PID=%-8s CPU=%-5s%% Repo=%s\n", $2, cpu, repo
}' | sort -t'=' -k2 -rn
''')
print("\n" + out_stats)

client.close()

print("\n" + "=" * 90)
print("⏱️  等待30秒测量新速度...")
print("=" * 90)

time.sleep(30)

# 测量速度
client2 = paramiko.SSHClient()
client2.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client2.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

s2, o2, e2 = client2.exec_command(r'''
RAW="NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

SIZE1=$(find "$RAW" -type f -exec stat -c%s {} \; 2>/dev/null | awk '{s+=$1} END {printf "%.0f", s}')
sleep 5
SIZE2=$(find "$RAW" -type f -exec stat -c%s {} \; 2>/dev/null | awk '{s+=$1} END {printf "%.0f", s}')

DIFF=$((SIZE2 - SIZE1))
MBPS=$((DIFF / 5 / 1048576))

echo "速度测试结果:"
echo "当前速度: ~${MBPS} MB/s"
echo "5秒增长: +$((DIFF/1048576)) MB"

echo ""
du -sh "$RAW" | awk '{print "总大小: " $1}'
''', timeout=30)

result = o2.read().decode(errors='replace').strip()
print(result)

client2.close()

print("\n" + "=" * 90)
print("✅ 超级加速部署完成!")
print("=" * 90)
