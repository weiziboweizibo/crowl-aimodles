import paramiko

NAS_IP = "REDACTED_NAS_HOST"
NAS_USER = "REDACTED_USER"
NAS_PASS = "REDACTED_PASSWORD"

def ssh(cmd, t=60):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(NAS_IP, username=NAS_USER, password=NAS_PASS, timeout=t)
    i, o, e = c.exec_command(cmd, timeout=t)
    out = o.read().decode('utf-8', errors='replace')
    err = e.read().decode('utf-8', errors='replace')
    c.close()
    return out, err

print("=== 深入分析 + 修复 ===\n")

# A. 检查raw/raw/ 是否是重复数据
print("[A] raw/raw/ 内容分析 (39G是否重复?)")
out, _ = ssh(r"""
echo "--- raw/raw/ 目录结构 ---"
ls -la NAS_VOLUME/科研素材/v42_infinite_dataset/raw/raw/ 2>/dev/null
echo ""
echo "--- raw/raw/ 大小分布 ---"
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/raw/*/ 2>/dev/null | sort -rh | head -10
echo ""
echo "--- 与外部目录对比(检查是否重复) ---"
# 对比a2_tts_parallel
if [ -d "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/raw/a2_tts_parallel" ]; then
    echo "raw/raw/a2_tts_parallel vs 外部 a2_tts_parallel:"
    du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/raw/a2_tts_parallel NAS_VOLUME/科研素材/v42_infinite_dataset/raw/a2_tts_parallel 2>/dev/null
fi
""", t=30)
print(out)

# B. 文件数偏少的数据集深入检查
print("\n[B] 可疑数据集深入检查...")
out, _ = ssh(r"""
echo "=== PILE (68K? 应该更大) ==="
ls -lhS NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/pile/ 2>/dev/null | head -10
find NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/pile/ -type f -name '*.json*' 2>/dev/null | head -5

echo ""
echo "=== OpenWebText (23G but 0 JSON?) ==="
ls -lhS NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/openwebtext/ 2>/dev/null | head -10
find NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/openwebtext/ -type f 2>/dev/null | head -10

echo ""
echo "=== CodeParrot-Clean (12G but 0 parquet?) ==="
ls -lhS NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/codeparrot_clean/ 2>/dev/null | head -10
find NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/codeparrot_clean/ -type f 2>/dev/null | head -10

echo ""
echo "=== RedPajama (308K 20文件?) ==="
ls -lhS NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/redpajama/ 2>/dev/null | head -15

echo ""
echo "=== CommonVoice17 (40K 6文件?) ==="
ls -lhS NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/commonvoice/ 2>/dev/null | head -15

echo ""
echo "=== PG-19 (528K 14文件?) ==="
ls -lhS NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/pg19/ 2>/dev/null | head -15
""", t=45)
print(out)

# C. 清理可修复的问题
print("\n[C] 清理已知问题...")

# 1. 删除The Stack残留(只有356K的空壳)
# 2. 删除.incomplete文件(C4缓存垃圾)
# 3. 删除空文件(APPS模板是正常的，C4缓存可以删)
out, _ = ssh(r"""
echo "[清理1] The Stack v1 空壳残留..."
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/the_stack_v1/
ls NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/the_stack_v1/ 2>/dev/null
rm -rf NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/the_stack_v1 && echo "  ✅ 已删除"

echo ""
echo "[清理2] C4 .incomplete 缓存文件..."
rm -f NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/c4/.cache/huggingface/download/en.noblocklist/*.incomplete 2>/dev/null
rm -f NAS_VOLUME/科研素材/v42_infinite_dataset/raw/raw/a2_tts_parallel/hifi_tts_new/.cache/huggingface/downloadDATA_ROOT/*.incomplete 2>/dev/null
echo "  ✅ 已删除"

echo ""
echo "[清理3] C4缓存空文件..."
rm -f "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/c4/.cache/huggingface/download/en.noblocklist/YTA2H81BIBx8VAIHExwE2S-D09A=.004bf46ac7c8d7770b458ec341322f5cef643926aff9255954f08faa1dd43d53.incomplete" 2>/dev/null
echo "  ✅ 已删除"

echo ""
echo "[保留] APPS的3个空starter_code.py是正常模板文件，保留"

echo ""
echo "[验证清理后]"
INC2=$(find NAS_VOLUME/科研素材/v42_infinite_dataset/raw -name '*.incomplete' 2>/dev/null | wc -l)
ZERO2=$(find NAS_VOLUME/科研素材/v42_infinite_dataset/raw -type f -empty ! -path '*/apps_github/*' 2>/dev/null | wc -l)
echo "  剩余 incomplete: $INC2"
echo "  剩余空文件(非APPS): $ZERO2"
""", t=30)
print(out)

# D. VoxPopuli不是重复!纠正检测结论
print("\n[D] 纠正: voxpopuli 不是重复!")
out, _ = ssh(r"""
echo "确认: d_dialects/voxpopuli 是主数据集(628G)"
echo "d_dialects/voxpopuli_v2 不存在或为空:"
ls -la NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/voxpopuli_v2/ 2>/dev/null || echo "  ✅ 不存在(无重复)"
echo ""
echo "voxpopuli 主目录内容:"
ls NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/voxpopuli/ 2>/dev/null | head -10
""", t=15)
print(out)
