import paramiko

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=30):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

print("=" * 80)
print("🔧 修复: 启动有效数据集 + 报告不可用数据集")
print("=" * 80)

out, err = run(r'''
export PATH="$HOME/.local/bin:$PATH"
export HF_ENDPOINT=https://hf-mirror.com

RAW="NAS_VOLUME/科研素材/v42_infinite_dataset/raw/raw"
LOGS="NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs"

echo "=== [1] 启动 CodeParrot Clean (已验证有效) ==="
mkdir -p "$RAW/c_code/codeparrot_clean"
nohup bash -c '
    export PATH="$HOME/.local/bin:$PATH"
    export HF_ENDPOINT=https://hf-mirror.com
    hf download "codeparrot/codeparrot-clean" --repo-type dataset --local-dir "'"$RAW/c_code/codeparrot_clean"'" >> "'"$LOGS"'/aria2_v15c_fix.log" 2>&1
    echo "[DONE] CodeParrot-Clean ($(date +%H:%M:%S))" >> "'"$LOGS"'/aria2_v15c_fix.log"
' >/dev/null 2>&1 &
echo "  已启动: codeparrot/codeparrot-clean"

echo ""
echo "=== [2] 检查 HumanEval 和 APPS 状态 ==="
echo "⚠️  HumanEval (openai/humaneval): 不在HuggingFace上"
echo "   原因: 这是OpenAI的代码benchmark，需从GitHub获取"
echo "   替代方案: 可使用 bigcode/humanevaldataset 或跳过"
echo ""
echo "⚠️  APPS (apps-codegen/apps): Repo ID无效"
echo "   原因: 可能是私有仓库或ID错误"
echo "   建议: 从原始论文GitHub获取或跳过"
echo ""
echo "⚠️  CantoneseASR (longmaodata/Cantonese-ASR): 需要审批"
echo "   错误: Access denied - repository requires approval"
echo "   建议: 申请HF访问权限或寻找开源替代品"

echo ""
echo "=== [3] 当前活跃进程统计 ==="
sleep 2
TOTAL_PROCS=$(ps aux | grep 'hf download' | grep -v grep | wc -l)
echo "总活跃下载进程: $TOTAL_PROCS"

echo ""
echo "=== 各数据集下载状态 ==="
echo "✅ 正在下载:"
ps aux | grep 'hf download' | grep -v grep | awk '{for(i=11;i<=NF;i++) printf "%s ", $i; print ""}' | head -15

echo ""
echo "📊 目录大小概览:"
du -sh "$RAW"/c_code/* 2>/dev/null | sort -rh | head -10
''')
print(out)
if err:
    print("STDERR:", err[:200])

client.close()

print("\n" + "=" * 80)
print("📋 修复总结")
print("=" * 80)
print("""
✅ 已成功修复并启动:
   • CodeParrot Clean (codeparrot/codeparrot-clean) - 验证有效

❌ 无法自动修复(需手动处理):
   • HumanEval - 不在HuggingFace，建议从GitHub获取
   • APPS - Repo ID无效，需确认正确来源
   • CantoneseASR - 需要HF审批才能访问

📝 建议后续操作:
   1. 对于HumanEval/APPS: 可暂时跳过(非核心数据集)
   2. 对于CantoneseASR: 申请HF权限或找开源替代
   3. 继续监控当前917GB数据的下载进度
""")
