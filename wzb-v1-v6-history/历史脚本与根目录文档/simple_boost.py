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
print("🚀 简化方案: 直接启动aria2c下载")
print("=" * 90)

# 1. The Stack v1
out1, _ = run(f'''
export LD_LIBRARY_PATH=NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib
ARIA2C=NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c
STACK_DIR={RAW}/c_code/the_stack_v1_aria2
mkdir -p $STACK_DIR

echo ">> 启动The Stack v1 (aria2c 16线程)"

nohup bash -c '
    export LD_LIBRARY_PATH=NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib
    cd {STACK_DIR}
    
    # 使用aria2c直接下载The Stack的主要数据文件
    NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c \
        -x 16 -s 16 -j 32 \
        --max-tries=5 --retry-wait=5 \
        --timeout=60 --continue=true \
        "https://hf-mirror.com/datasets/bigcode/the-stack/resolve/mainDATA_ROOT/train-00000-of-00001.parquet" \
        "https://hf-mirror.com/datasets/bigcode/the-stack/resolve/mainDATA_ROOT/test-00000-of-00001.parquet" \
        "https://hf-mirror.com/datasets/bigcode/the-stack/resolve/mainDATA_ROOT/validation-00000-of-00001.parquet" \
        -l {LOGS}/stack.log 2>&1
    
    echo "[DONE] Stack-Aria2" >> {LOGS}/aria2c_ultimate.log
' >/dev/null 2>&1 &
echo "✅ The Stack v1 PID: $!"
''')
print("[1] " + out1.split('\n')[-1] if out1 else "")

# 2. HPLT 3.0
out2, _ = run(f'''
export LD_LIBRARY_PATH=NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib
HPLT_DIR={RAW}/b_text/hplt_3.0_aria2
mkdir -p $HPLT_DIR

nohup bash -c '
    export LD_LIBRARY_PATH=NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib
    cd {HPLT_DIR}
    NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c \
        -x 16 -s 16 -j 24 \
        --max-tries=5 --retry-wait=5 --continue=true \
        "https://hf-mirror.com/datasets/HPLT/HPLT3.0/resolve/mainDATA_ROOT/train/00000.parquet" \
        "https://hf-mirror.com/datasets/HPLT/HPLT3.0/resolve/mainDATA_ROOT/validation/00000.parquet" \
        -l {LOGS}/hplt.log 2>&1
    echo "[DONE] HPLT-Aria2" >> {LOGS}/aria2c_ultimate.log
' >/dev/null 2>&1 &
echo "✅ HPLT 3.0 PID: $!"
''')
print("[2] " + out2.split('\n')[-1] if out2 else "")

# 3. WikiText-103
out3, _ = run(f'''
export LD_LIBRARY_PATH=NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib
WIKI_DIR={RAW}/b_text/wikitext103_aria2
mkdir -p $WIKI_DIR

nohup bash -c '
    export LD_LIBRARY_PATH=NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib
    cd {WIKI_DIR}
    NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c \
        -x 16 -s 16 \
        "https://hf-mirror.com/datasets/wikitext/wikitext-103-v1/resolve/main/wiki.test.parquet" \
        "https://hf-mirror.com/datasets/wikitext/wikitext-103-v1/resolve/main/wiki.train.parquet" \
        "https://hf-mirror.com/datasets/wikitext/wikitext-103-v1/resolve/main/wiki.validation.parquet" \
        -l {LOGS}/wikitext.log 2>&1
    echo "[DONE] WikiText-Aria2" >> {LOGS}/aria2c_ultimate.log
' >/dev/null 2>&1 &
echo "✅ WikiText-103 PID: $!"
''')
print("[3] " + out3.split('\n')[-1] if out3 else "")

time.sleep(40)

# 测量速度
client2 = paramiko.SSHClient()
client2.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client2.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

s2, o2, e2 = client2.exec_command(f'''
RAW={RAW}
SIZE1=$(find "$RAW" -type f -exec stat -c%s {{}} \; 2>/dev/null | awk '{{s+=$1}} END {{printf "%.0f", s}}')
sleep 5
SIZE2=$(find "$RAW" -type f -exec stat -c%s {{}} \; 2>/dev/null | awk '{{s+=$1}} END {{printf "%.0f", s}}')

DIFF=$((SIZE2 - SIZE1))
MBPS=$((DIFF / 5 / 1048576))

echo "===== 最终速度测试 ====="
echo "当前速度: ${{MBPS}} MB/s"
echo "5秒增长: +$((DIFF/1048576)) MB"

echo ""
echo "=== 进程统计 ==="
echo "aria2c: $(ps aux | grep aria2c | grep -v grep | wc -l) 个"
echo "HF CLI: $(ps aux | grep 'hf download' | grep -v grep | wc -l) 个"

du -sh "$RAW" | awk '{{print "总大小: " $1}}
''', timeout=30)

result = o2.read().decode(errors='replace').strip()
print("\n" + result)

client2.close()

print("\n" + "=" * 90)
print("✅ aria2c加速部署完成!")
print("=" * 90)
