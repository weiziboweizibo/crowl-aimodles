import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

print("=== Simple Direct Download ===\n")

FLEURS = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs"

# Step 1: Kill stuck process
print("[1] Cleaning up...")
stdin, stdout, stderr = ssh.exec_command('kill 520147 2>/dev/null; echo done', timeout=5)
print("  " + stdout.read().decode().strip())

# Step 2: Find which specific parquet file is missing
print("\n[2] Finding missing parquet...")
cmd = '''cd "''' + FLEURS + '''/parquet-data/all"
echo "Existing parquets:"
ls *.parquet 2>/dev/null | sort
echo "---"
echo "Missing test files:"
for i in $(seq 0 16); do
    fn=$(printf "test-%05d-of-00017.parquet" $i)
    [ ! -f "$fn" ] && echo "  MISSING: $fn"
done
echo "Missing train files:"
for i in $(seq 0 56); do
    fn=$(printf "train-%05d-of-00057.parquet" $i)
    [ ! -f "$fn" ] && echo "  MISSING: $fn"
done
'''
stdin, stdout, stderr = ssh.exec_command(cmd, timeout=15)
parquet_check = stdout.read().decode()
print(parquet_check)

# Step 3: Count missing audio dirs vs expected (~102 languages × 3 splits)
print("\n[3] Audio completeness...")
cmd2 = '''cd "''' + FLEURS + '''"
echo "Audio language dirs:"
ls -d data/*/ 2>/dev/null | wc -l
echo "Expected ~100+ languages"
echo "---Sample missing check---"
# Check if common languages exist
for lang in en_us zh_cn de_de fr_fr es_es ja_jp ko_kr ru_ru it_it pt_BR ar_eg; do
    [ ! -d "data/$lang" ] && echo "  NO: data/$lang"
done
'''
stdin, stdout, stderr = ssh.exec_command(cmd2, timeout=15)
print(stdout.read().decode())

# Step 4: Download missing parquet with curl + launch background downloads for all missing
print("\n[4] Launching curl downloads...")

download_cmd = r'''
cd "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs/parquet-data/all"

# Download any missing test parquet
for i in $(seq 0 16); do
    fn=$(printf "test-%05d-of-00017.parquet" $i)
    if [ ! -f "$fn" ]; then
        echo "Downloading $fn ..."
        curl -L -f -C - --connect-timeout 15 --max-time 1800 \
            -o "$fn.tmp" \
            "https://hf-mirror.com/datasets/google/fleurs/resolve/main/parquet-data/all/$fn" \
            && mv "$fn.tmp" "$fn" && echo "  OK: $fn" || echo "  FAIL: $fn" &
    fi
done

# Download any missing train parquet  
for i in $(seq 0 56); do
    fn=$(printf "train-%05d-of-00057.parquet" $i)
    if [ ! -f "$fn" ]; then
        echo "Downloading $fn ..."
        curl -L -f -C - --connect-timeout 15 --max-time 1800 \
            -o "$fn.tmp" \
            "https://hf-mirror.com/datasets/google/fleurs/resolve/main/parquet-data/all/$fn" \
            && mv "$fn.tmp" "$fn" && echo "  OK: $fn" || echo "  FAIL: $fn" &
    fi
done

echo "Background downloads launched"
jobs -l
'''

stdin, stdout, stderr = ssh.exec_command(download_cmd, timeout=30)
dl_output = stdout.read().decode()
print(dl_output[:800])

# Wait briefly then check network
print("\n[5] Waiting 10s then checking speed...")
time.sleep(10)

net_cmd = 'RX1=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); sleep 10; RX2=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); echo "$(( (RX2-RX1)/1048576 ))MB/$(( (RX2-RX1)/10485760 ))MBps"'
stdin, stdout, stderr = ssh.exec_command(net_cmd, timeout=20)
print("Network: " + stdout.read().decode().strip())

size_cmd = 'du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs/'
stdin, stdout, stderr = ssh.exec_command(size_cmd, timeout=10)
print("FLEURS: " + stdout.read().decode().strip())

ssh.close()
