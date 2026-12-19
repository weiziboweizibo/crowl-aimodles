import paramiko

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=60):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

print("=" * 80)
print("🔧 修复: 使用curl直接下载 HumanEval")
print("=" * 80)

script = r'''
export PATH="$HOME/.local/bin:$PATH"

RAW="NAS_VOLUME/科研素材/v42_infinite_dataset/raw"
HE_DIR="$RAW/c_code/humaneval_github"
LOGS="NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs"

echo ">> 创建目录..."
mkdir -p "$HE_DIRDATA_ROOT"
cd "$HE_DIRDATA_ROOT"

echo ""
echo ">> 下载 HumanEval.jsonl.gz 从GitHub..."
curl -L --retry 3 --retry-delay 5 \
    -o HumanEval.jsonl.gz \
    "https://github.com/openai/human-eval/raw/masterDATA_ROOT/HumanEval.jsonl.gz" \
    2>&1 | tail -5

if [ -f HumanEval.jsonl.gz ]; then
    echo ""
    echo ">> 解压..."
    gunzip -f HumanEval.jsonl.gz
    
    if [ -f HumanEval.jsonl ]; then
        LINES=$(wc -l < HumanEval.jsonl)
        SIZE=$(du -sh HumanEval.jsonl | awk '{print $1}')
        echo ""
        echo "✅ HumanEval 下载成功!"
        echo "   文件: $SIZE ($LINES 行)"
        echo "   路径: $HE_DIRDATA_ROOT/HumanEval.jsonl"
        
        # 显示前3行预览
        echo ""
        echo ">> 数据预览 (前3行):"
        head -3 HumanEval.jsonl | python3 -c "
import sys, json
for i, line in enumerate(sys.stdin, 1):
    try:
        data = json.loads(line)
        print(f'  Task {i}: {data[\"task_id\"]} - {data[\"prompt\"][:80]}...')
    except:
        pass
" 2>/dev/null || head -3 HumanEval.jsonl | cut -c1-100
        
        echo "[DONE] HumanEval-GitHub ($(date +%H:%M:%S))" >> "$LOGS/aria2_v16_github.log"
    else
        echo "❌ 解压失败"
    fi
else
    echo "❌ 下载失败，尝试备用URL..."
    
    # 备用: 直接下载解压后的版本
    curl -L --retry 3 --retry-delay 10 --max-time 120 \
        -o HumanEval.jsonl \
        "https://raw.githubusercontent.com/openai/human-eval/masterDATA_ROOT/HumanEval.jsonl" \
        2>&1 | tail -3
    
    if [ -f HumanEval.jsonl ] && [ $(wc -l < HumanEval.jsonl) -gt 0 ]; then
        LINES=$(wc -l < HumanEval.jsonl)
        SIZE=$(du -sh HumanEval.jsonl | awk '{print $1}')
        echo "✅ HumanEval 下载成功(备用方案): $SIZE ($LINES 行)"
        echo "[DONE] HumanEval-GitHub-Backup ($(date +%H:%M:%S))" >> "$LOGS/aria2_v16_github.log"
    else
        echo "❌ 所有下载方式都失败了"
    fi
fi
'''

out, err = run(script)
print(out)
if err:
    print("STDERR:", err[:300])

client.close()

print("\n" + "=" * 80)
print("✅ HumanEval 下载完成!")
print("=" * 80)
