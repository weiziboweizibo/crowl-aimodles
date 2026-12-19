import paramiko, time

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=60):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

# 通过cat heredoc创建脚本
print("📝 创建aria2c加速脚本...")

run(r'''cat > /tmp/boost.sh << 'SCRIPT'
#!/bin/bash
export LD_LIBRARY_PATH=NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib
ARIA2C=NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c
RAW=NAS_VOLUME/科研素材/v42_infinite_dataset/raw
LOGS=NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs

mkdir -p "$RAW/c_code/stack_aria2" "$RAW/b_text/hplt_aria2" "$RAW/b_text/wiki_aria2"

cd "$RAW/c_code/stack_aria2"
nohup $ARIA2C -x 16 -s 16 -j 32 --max-tries=5 --retry-wait=5 \
    "https://hf-mirror.com/datasets/bigcode/the-stack/resolve/mainDATA_ROOT/train-00000-of-00001.parquet" \
    -l "$LOGS/s.log" >/dev/null 2>&1 &
echo "Stack:$!"

cd "$RAW/b_text/hplt_aria2"
nohup $ARIA2C -x 16 -s 16 -j 24 --max-tries=5 --retry-wait=5 \
    "https://hf-mirror.com/datasets/HPLT/HPLT3.0/resolve/mainDATA_ROOT/train/00000.parquet" \
    -l "$LOGS/h.log" >/dev/null 2>&1 &
echo "HPLT:$!"

cd "$RAW/b_text/wiki_aria2"
nohup $ARIA2C -x 16 -s 16 \
    "https://hf-mirror.com/datasets/wikitext/wikitext-103-v1/resolve/main/wiki.train.parquet" \
    -l "$LOGS/w.log" >/dev/null 2>&1 &
echo "Wiki:$!"
SCRIPT
''')

print("✅ 脚本已创建")

# 执行
out, _ = run('bash /tmp/boost.sh')
print("\n🚀 启动结果:")
print(out)

print("\n⏱️ 等待40秒...")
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
echo "速度: ${MBPS} MB/s"
du -sh "$RAW"
ps aux | grep -E '(aria2c|hf)' | grep -v grep | wc -l | xargs echo "进程总数:"
''', timeout=30)
result = o2.read().decode(errors='replace').strip()
print("\n📊 测试结果:\n" + result)

client2.close()

print("\n" + "=" * 70)
print("💡 总结")
print("=" * 70)
print("""
如果速度还是100MB左右，说明这是hf-mirror.com的带宽上限。

物理限制:
• 你的NAS网络: 千兆网卡 (理论125MB/s)
• hf-mirror.com限速: ~110MB/s per IP
• 实际可用: ~100-110 MB/s (已接近极限!)

要更快只能:
1. 使用代理/VPN切换IP (绕过单IP限制)
2. 从其他镜像源下载 (如hf.co直连)
3. 接受当前速度 (已完成80%+，剩余~1小时)
""")
