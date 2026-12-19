import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

print("=== Download Missing Language Dirs ===\n")

FLEURS = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs"

# Step 1: Get all expected languages from hf-mirror API and find which are missing locally
print("[1] Finding missing languages...")
cmd = r'''
# Get expected languages from API
curl -s "https://hf-mirror.com/api/datasets/google/fleurs" | python3 -c "
import sys,json,os
d=json.load(sys.stdin)
siblings=d.get('siblings',[])
langs=set()
for s in siblings:
    rf=s.get('rfilename','')
    parts=rf.split('/')
    if len(parts)>=2 and parts[0]=='data':
        langs.add(parts[1])
print(f'Expected languages: {len(langs)}')
for l in sorted(langs):
    print(l)
" > /tmp/fleurs_all_langs.txt 2>/dev/null

# Get existing local languages  
ls -d NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleursDATA_ROOT/*/ 2>/dev/null | sed 's|.*DATA_ROOT/||;s|/$||' | sort > /tmp/fleurs_have_langs.txt

# Compute difference
echo "--- Missing languages ---"
comm -23 /tmp/fleurs_all_langs.txt /tmp/fleurs_have_langs.txt > /tmp/fleurs_miss_langs.txt
MISSING=$(wc -l < /tmp/fleurs_miss_langs.txt)
echo "Missing: $MISSING languages"
cat /tmp/fleurs_miss_langs.txt | head -30
if [ "$MISSING" -gt 30 ]; then
    echo "... and $((MISSING-30)) more"
fi
'''

stdin, stdout, stderr = ssh.exec_command(cmd, timeout=45)
result = stdout.read().decode()
print(result)

# Step 2: Launch parallel curl downloads for each missing language's files
print("\n[2] Launching parallel downloads for missing languages...")

download_cmd = r'''
MIRROR="https://hf-mirror.com"
BASE="NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs"
LOG="/tmp/fleurs_lang_dl.log"

echo "[$(date)] Starting language downloads" >> $LOG

# Read missing langs and download each one's files
cat /tmp/fleurs_miss_langs.txt | while read LANG; do
    [ -z "$LANG" ] && continue
    
    echo "[$(date)] === Downloading $LANG ===" >> $LOG
    
    # Files to download for this language: tsv files + tar.gz files
    FILES=(
        "data/$LANG/dev.tsv"
        "data/$LANG/test.tsv" 
        "data/$LANG/train.tsv"
        "data/$LANG/audio/dev.tar.gz"
        "data/$LANG/audio/test.tar.gz"
        "data/$LANG/audio/train.tar.gz"
    )
    
    for REL in "${FILES[@]}"; do
        LOCAL="$BASE/$REL"
        
        # Skip if exists and non-empty
        if [ -f "$LOCAL" ] && [ "$(stat -c%s "$LOCAL" 2>/dev/null)" -gt 1000 ]; then
            continue
        fi
        
        URL="$MIRROR/datasets/google/fleurs/resolve/main/$REL"
        mkdir -p "$(dirname "$LOCAL")"
        
        echo "[$(date)] -> $REL" >> $LOG
        
        # Background curl with resume
        (
            curl -sL -f --connect-timeout 15 --max-time 1800 \
                -C - -o "${LOCAL}.tmp" "$URL" 2>>$LOG \
                && mv "${LOCAL}.tmp}" "$LOCAL" \
                && echo "[$(date)] OK: $REL" >> $LOG \
                || echo "[$(date)] FAIL: $REL" >> $LOG
        ) &
    done
done

echo "All download jobs launched"
echo "Background jobs:"
jobs -l | wc -l
echo "processes:"
ps aux | grep 'curl.*fleurs' | grep -v grep | wc -l
'''

stdin, stdout, stderr = ssh.exec_command(download_cmd, timeout=30)
dl_result = stdout.read().decode()
print(dl_result[:600])

# Step 3: Wait and check speed
print("\n[3] Waiting 15s then checking speed...")
time.sleep(15)

checks = [
    ("Curl processes", "ps aux | grep 'curl.*fleurs' | grep -v grep | wc -l; ps aux | grep 'curl.*fleurs' | grep -v grep | head -5"),
    ("Net 10s", 'RX1=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); sleep 10; RX2=$(cat /proc/net/dev | grep eth0 | awk "{print $2}"); echo "$(( (RX2-RX1)/1048576 ))MB/$(( (RX2-RX1)/10485760 ))MBps"'),
    ("DL Log", 'tail -20 /tmp/fleurs_lang_dl.log 2>/dev/null'),
]

for title, cmd in checks:
    print("\n--- " + title + " ---")
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=25)
    out = stdout.read().decode().strip()
    if out:
        print(out)

ssh.close()
