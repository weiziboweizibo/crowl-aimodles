import paramiko

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=90):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

print("=" * 90)
print("📊 数据集下载进度全面报告")
print("=" * 90)

# 全局统计
out, _ = run(r'''
RAW=NAS_VOLUME/科研素材/v42_infinite_dataset/raw
echo "===== 全局状态 ====="
du -sh $RAW
find $RAW -type f 2>/dev/null | wc -l | xargs echo "文件总数:"
ps aux | grep -E '(hf download|aria2c)' | grep -v grep | wc -l | xargs echo "活跃进程:"

echo ""
echo "===== 实时速度 (10秒采样) ====="
SIZE1=$(find $RAW -type f -exec stat -c%s {} \; 2>/dev/null | awk '{s+=$1} END {printf "%.0f", s}')
sleep 10
SIZE2=$(find $RAW -type f -exec stat -c%s {} \; 2>/dev/null | awk '{s+=$1} END {printf "%.0f", s}')
DIFF=$((SIZE2-SIZE1))
MBPS=$((DIFF/10/1048576))
echo "当前速度: ~${MBPS} MB/s"
echo "增长: +$((DIFF/1048576)) MB in 10s"
''')
print(out)

# Phase-A
print("\n" + "-" * 90)
print("🎵 Phase-A: 音频数据集")
print("-" * 90)
out, _ = run(r'''RAW=NAS_VOLUME/科研素材/v42_infinite_dataset/raw
for d in phase_a_audio a_a1_zh_dialogue a_a1_en_dialogue a2_tts_parallel a_a1_multi_dialogue phase_a_audio/voxforge phase_a_audio/bengali a3_music_env; do
    if [ -d "$RAW/$d" ]; then du -sh "$RAW/$d"; fi
done''')
print(out)

# Phase-B
print("\n" + "-" * 90)
print("📝 Phase-B: 长文本数据集")
print("-" * 90)
out, _ = run(r'''RAW=NAS_VOLUME/科研素材/v42_infinite_dataset/raw
for d in b_text/c4 b_text/wikipedia b_text/hplt_3.0 b_text/wikitext103 b_text/arxiv phase_b_text; do
    if [ -d "$RAW/$d" ]; then du -sh "$RAW/$d"; fi
done''')
print(out)

# Phase-C
print("\n" + "-" * 90)
print("💻 Phase-C: 代码数据集")
print("-" * 90)
out, _ = run(r'''RAW=NAS_VOLUME/科研素材/v42_infinite_dataset/raw
for d in c_code/the_stack_v1 c_code/refinecode_fix c_code/codealpaca_fix c_code/codeparrot_clean c_code/humaneval_github c_code/apps_github phase_c_code; do
    if [ -d "$RAW/$d" ]; then du -sh "$RAW/$d"; fi
done''')
print(out)

# Phase-D
print("\n" + "-" * 90)
print("🗣️ Phase-D: 方言数据集")
print("-" * 90)
out, _ = run(r'''RAW=NAS_VOLUME/科研素材/v42_infinite_dataset/raw
for d in d_dialects/fleurs d_dialects/commonvoice d_dialects/cantonese_asr_fix phase_d_dialect; do
    if [ -d "$RAW/$d" ]; then du -sh "$RAW/$d"; fi
done''')
print(out)

# 进程详情
print("\n" + "-" * 90)
print("🔄 活跃进程")
print("-" * 90)
out, _ = run(r'''
echo "HF Download:"
ps aux | grep 'hf download' | grep -v grep | head -8 | awk '{printf "  PID=%s CPU=%s%%\n",$2,$3}'
echo "aria2c:"
ps aux | grep aria2c | grep -v grep | awk '{printf "  PID=%s CPU=%s%%\n",$2,$3}
TOTAL=$(ps aux | grep -E '(hf download|aria2c)' | grep -v grep | wc -l)
echo "总计: $TOTAL 个进程"
''')
print(out)

client.close()
