import paramiko, time

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=60):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

# 先上传脚本到NAS
script_content = r'''#!/bin/bash
export LD_LIBRARY_PATH=NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib
ARIA2C=NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c
RAW=NAS_VOLUME/科研素材/v42_infinite_dataset/raw
LOGS=NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs

echo "=== aria2c 加速启动 ==="

# The Stack v1
mkdir -p "$RAW/c_code/the_stack_v1_aria2"
cd "$RAW/c_code/the_stack_v1_aria2"
nohup $ARIA2C -x 16 -s 16 -j 32 --max-tries=5 --retry-wait=5 --continue=true \
    "https://hf-mirror.com/datasets/bigcode/the-stack/resolve/mainDATA_ROOT/train-00000-of-00001.parquet" \
    "https://hf-mirror.com/datasets/bigcode/the-stack/resolve/mainDATA_ROOT/test-00000-of-00001.parquet" \
    -l "$LOGS/stack.log" >/dev/null 2>&1 &
echo "Stack PID: $!"

# HPLT 3.0
mkdir -p "$RAW/b_text/hplt_3.0_aria2"
cd "$RAW/b_text/hplt_3.0_aria2"
nohup $ARIA2C -x 16 -s 16 -j 24 --max-tries=5 --retry-wait=5 --continue=true \
    "https://hf-mirror.com/datasets/HPLT/HPLT3.0/resolve/mainDATA_ROOT/train/00000.parquet" \
    "https://hf-mirror.com/datasets/HPLT/HPLT3.0/resolve/mainDATA_ROOT/validation/00000.parquet" \
    -l "$LOGS/hplt.log" >/dev/null 2>&1 &
echo "HPLT PID: $!"

# WikiText-103
mkdir -p "$RAW/b_text/wikitext103_aria2"
cd "$RAW/b_text/wikitext103_aria2"
nohup $ARIA2C -x 16 -s 16 \
    "https://hf-mirror.com/datasets/wikitext/wikitext-103-v1/resolve/main/wiki.train.parquet" \
    "https://hf-mirror.com/datasets/wikitext/wikitext-103-v1/resolve/main/wiki.test.parquet" \
    -l "$LOGS/wikitext.log" >/dev/null 2>&1 &
echo "WikiText PID: $!"

sleep 2
echo ""
echo "=== 进程统计 ==="
echo "aria2c: $(ps aux | grep aria2c | grep -v grep | wc -l)"
echo "HF: $(ps aux | grep 'hf download' | grep -v grep | wc -l)"
'''

# 上传脚本
sftp = client.open_sftp()
with sftp.file('/tmp/boost_aria2.sh', 'w') as f:
    f.write(script_content)
sftp.close()
print("✅ 脚本已上传到NAS")

# 执行脚本
out, _ = run('chmod +x /tmp/boost_aria2.sh && bash /tmp/boost_aria2.sh')
print("\n" + out)

print("\n⏱️ 等待40秒后测量速度...")
time.sleep(40)

# 测量
client2 = paramiko.SSHClient()
client2.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client2.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

s2, o2, e2 = client2.exec_command(r'''
RAW=NAS_VOLUME/科研素材/v42_infinite_dataset/raw
SIZE1=$(find "$RAW" -type f -exec stat -c%s {} \; 2>/dev/null | awk '{s+=$1} END {printf "%.0f", s}')
sleep 5
SIZE2=$(find "$RAW" -type f -exec stat -c%s {} \; 2>/dev/null | awk '{s+=$1} END {printf "%.0f", s}')
DIFF=$((SIZE2-SIZE1))
MBPS=$((DIFF/5/1048576))
echo "速度: ${MBPS} MB/s (+$((DIFF/1048576)) MB in 5s)"
du -sh "$RAW"
''', timeout=30)
result = o2.read().decode(errors='replace').strip()
print(result)

client2.close()
print("\n✅ 完成!")
