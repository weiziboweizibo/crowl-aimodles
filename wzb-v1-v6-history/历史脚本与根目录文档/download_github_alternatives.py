import paramiko, time

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=120):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

RAW="NAS_VOLUME/科研素材/v42_infinite_dataset/raw"
LOGS="NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs"

print("=" * 80)
print("🚀 下载缺失数据集的GitHub/HF替代品")
print("=" * 80)

script = r'''
export PATH="$HOME/.local/bin:$PATH"

echo "============================================================"
echo "[1/3] 下载 HumanEval (OpenAI代码benchmark)"
echo "============================================================"

mkdir -p "''' + RAW + r'''/c_code/humaneval_github"
cd "''' + RAW + r'''/c_code/humuneval_github"

if [ -f "data/HumanEval.jsonl" ]; then
    echo "  ✅ HumanEval 已存在，跳过下载"
else
    echo "  >> 正在从GitHub克隆..."
    git clone --depth 1 https://github.com/openai/human-eval.git temp_clone 2>&1 | tail -5
    
    if [ -d "temp_cloneDATA_ROOT" ]; then
        echo "  >> 复制数据文件..."
        cp -r temp_cloneDATA_ROOT/* ./ 2>/dev/null || mkdir -p data && cp temp_cloneDATA_ROOT/* data/ 2>/dev/null
        gunzip -f data/HumanEval.jsonl.gz 2>/dev/null || true
        
        if [ -f "data/HumanEval.jsonl" ]; then
            LINES=$(wc -l < data/HumanEval.jsonl)
            SIZE=$(du -sh data/HumanEval.jsonl | awk '{print $1}')
            echo "  ✅ HumanEval下载完成: $SIZE ($LINES 行)"
        else
            echo "  ❌ 数据文件未找到，尝试直接下载..."
            curl -L -o data/HumanEval.jsonl.gz https://github.com/openai/human-eval/raw/masterDATA_ROOT/HumanEval.jsonl.gz 2>&1 | tail -2
            gunzip -f data/HumanEval.jsonl.gz 2>/dev/null || true
        fi
        
        rm -rf temp_clone
    else
        echo "  ❌ 克隆失败"
    fi
fi

echo ""
echo "============================================================"
echo "[2/3] 下载 APPS (代码生成挑战数据集)"
echo "============================================================"

mkdir -p "''' + RAW + r'''/c_code/apps_github"
cd "''' + RAW + r'''/c_code/apps_github"

if [ "$(ls -A . 2>/dev/null | wc -l)" -gt 10 ]; then
    echo "  ✅ APPS 已存在，跳过下载"
else
    echo "  >> 从Berkeley服务器下载APPS (~1.3GB)..."
    
    nohup bash -c '
        cd "''' + RAW + r'''/c_code/apps_github"
        
        # 尝试aria2c
        if [ -x NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c ]; then
            export LD_LIBRARY_PATH=NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib
            NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c -x 16 -s 16 \
                --max-tries=5 --retry-wait=10 --timeout=60 \
                -o APPS.tar.gz \
                "https://people.eecs.berkeley.edu/~hendrycks/APPS.tar.gz" 2>&1
        else
            curl -L -o APPS.tar.gz "https://people.eecs.berkeley.edu/~hendrycks/APPS.tar.gz" 2>&1
        fi
        
        if [ -f APPS.tar.gz ]; then
            echo "  >> 解压APPS..."
            tar xzf APPS.tar.gz 2>&1 | tail -3
            rm -f APPS.tar.gz
            echo "[DONE] APPS-GitHub ($(date +%H:%M:%S))" >> "''' + LOGS + r'''/aria2_v16_github.log"
            echo "  ✅ APPS下载完成"
        else
            echo "  ❌ APPS下载失败" >> "''' + LOGS + r'''/aria2_v16_github.log"
        fi
    ' >/dev/null 2>&1 &
    
    echo "  >> APPS下载已在后台启动 (PID: $!)"
    sleep 1
fi

echo ""
echo "============================================================"
echo "[3/3] Cantonese ASR 替代方案: Common Voice 17.0"
echo "============================================================"

CV_DIR="''' + RAW + r'''/d_dialects/commonvoice"
mkdir -p "$CV_DIR"

if [ -d "$CV_DIR" ] && [ $(find "$CV_DIR" -type f 2>/dev/null | wc -l) -gt 20 ]; then
    echo "  ✅ Common Voice 17.0 已有足够数据"
else
    echo "  >> 启动 Common Voice 17.0 下载 (包含粤语zh-HK)..."
    
    nohup bash -c '
        export PATH="$HOME/.local/bin:$PATH"
        export HF_ENDPOINT=https://hf-mirror.com
        hf download "mozilla-foundation/common_voice_17_0" --repo-type dataset --local-dir "'"$CV_DIR"'" 2>&1 | tail -20
        echo "[DONE] CommonVoice17-Cantonese ($(date +%H:%M:%S))" >> "''' + LOGS + r'''/aria2_v16_cantonese.log"
    ' >/dev/null 2>&1 &
    
    echo "  >> Common Voice 17.0 已在后台启动"
    sleep 1
fi

sleep 3

echo ""
echo "============================================================"
echo "✅ 所有任务已启动"
echo "============================================================"

echo ""
echo "=== 任务状态 ==="

echo ""
echo "1️⃣  HumanEval:"
HE_FILES=$(find "''' + RAW + r'''/c_code/humaneval_github" -name "*.jsonl" -type f 2>/dev/null | wc -l)
if [ "$HE_FILES" -gt 0 ]; then
    HE_SIZE=$(du -sh "''' + RAW + r'''/c_code/humaneval_githubDATA_ROOT/HumanEval.jsonl" 2>/dev/null | awk '{print $1}')
    echo "   ✅ 已完成: $HE_SIZE ($HE_FILES 个JSONL文件)"
else
    echo "   ⏳ 下载中或等待开始..."
fi

echo ""
echo "2️⃣  APPS:"
APPS_FILES=$(find "''' + RAW + r'''/c_code/apps_github" -type f 2>/dev/null | wc -l)
APPS_SIZE=$(du -sh "''' + RAW + r'''/c_code/apps_github" 2>/dev/null | awk '{print $1}')
echo "   文件数: $APPS_FILES, 大小: $APPS_SIZE"

echo ""
echo "3️⃣  Cantonese (Common Voice 17.0):"
CV_FILES=$(find "$CV_DIR" -type f 2>/dev/null | wc -l)
CV_SIZE=$(du -sh "$CV_DIR" 2>/dev/null | awk '{print $1}')
echo "   文件数: $CV_FILES, 大小: $CV_SIZE"

echo ""
echo "=== 活跃的后台进程 ==="
ps aux | grep -E '(git clone|aria2c|curl.*APPS|hf download)' | grep -v grep | awk '{printf "  PID=%s CPU=%s%% %s\n",$2,$3,$11}' | head -10

TOTAL_PROCS=$(ps aux | grep -E '(git clone|aria2c|curl.*APPS|hf download)' | grep -v grep | wc -l)
echo ""
echo "总计: $TOTAL_PROCS 个活跃进程"
'''

out, err = run(script)
print(out)
if err:
    print("STDERR:", err[:500])

client.close()

print("\n" + "=" * 80)
print("✅ 完成！三个缺失数据集已处理")
print("=" * 80)
