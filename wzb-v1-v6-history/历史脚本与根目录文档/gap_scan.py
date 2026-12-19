import paramiko

NAS_IP = "REDACTED_NAS_HOST"
NAS_USER = "REDACTED_USER"
NAS_PASS = "REDACTED_PASSWORD"
BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

def ssh(cmd, t=120):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(NAS_IP, username=NAS_USER, password=NAS_PASS, timeout=t)
    i, o, e = c.exec_command(cmd, timeout=t)
    out = o.read().decode('utf-8', errors='replace')
    err = e.read().decode('utf-8', errors='replace')
    c.close()
    return out, err

print("=" * 70)
print("  🔍 精确缺口分析 — 找出0.4TB缺什么")
print("=" * 70)

# 1. C4 数据集不完整文件详情
print("\n[1] C4 不完整文件:")
out, _ = ssh(f"find {BASE}/b_text -name '*.incomplete' -ls 2>/dev/null")
print(out if out.strip() else "(无)")
# 检查C4目录结构
out, _ = ssh(f"du -sh {BASE}/b_text/*/ 2>/dev/null | sort -rh")
print("\nb_text 子目录:")
print(out)

# 2. Wikipedia 文件完整性
print("\n[2] Wikipedia 文件列表及大小:")
out, _ = ssh(f"ls -lhS {BASE}/b_text/wiki_*.bz2 2>/dev/null")
if out.strip():
    lines = out.strip().split('\n')
    print(f"共 {len(lines)} 个wiki文件")
    for l in lines[:10]:
        print(f"  {l}")
    if len(lines) > 10:
        print(f"  ... 还有 {len(lines)-10} 个")
else:
    print("(无wiki文件)")

# 3. phase_d_dialect 是空的!
print("\n[3] phase_d_dialect (空目录!):")
out, _ = ssh(f"ls -laR {BASE}/phase_d_dialect/ 2>/dev/null | head -20")
print(out)

# 4. a2_tts_parallel/hifi_tts 完整性
print("\n[4] hifi_tts parquet 完整性:")
out, _ = ssh(f"find {BASE}/a2_tts_parallel -name '*.parquet' | wc -l")
print(f"  parquet数量: {out.strip()}")
out, _ = ssh(f"find {BASE}/a2_tts_parallel -name '*.incomplete' 2>/dev/null")
if out.strip():
    print(f"  不完整:\n{out}")

# 5. phase_a_audio 详情
print("\n[5] phase_a_audio 结构:")
out, _ = ssh(f"du -sh {BASE}/phase_a_audio/*/ 2>/dev/null | sort -rh | head -15")
print(out)

# 6. a_a1_zh_dialogue 详情
print("\n[6] a_a1_zh_dialogue 结构:")
out, _ = ssh(f"du -sh {BASE}/a_a1_zh_dialogue/*/ 2>/dev/null | sort -rh | head -15")
print(out)

# 7. a_a1_multi_dialogue 详情
print("\n[7] a_a1_multi_dialogue 结构:")
out, _ = ssh(f"du -sh {BASE}/a_a1_multi_dialogue/*/ 2>/dev/null | sort -rh | head -10")
print(out)

# 8. raw/raw/ 目录(嵌套的raw?)
print("\n[8] raw/raw/ 内容:")
out, _ = ssh(f"du -sh {BASE}/raw/*/ 2>/dev/null | sort -rh | head -10")
print(out)

# 9. c_code 和 phase_c_code
print("\n[9] code相关:")
out, _ = ssh(f"du -sh {BASE}/c_code/*/ 2>/dev/null | sort -rh; echo '---'; du -sh {BASE}/phase_c_code/*/ 2>/dev/null | sort -rh")
print(out)

# 10. phase_b_text
print("\n[10] phase_b_text:")
out, _ = ssh(f"ls -lhS {BASE}/phase_b_text/ 2>/dev/null | head -20")
print(out)

# 11. a_a1_en_dialogue
print("\n[11] a_a1_en_dialogue:")
out, _ = ssh(f"du -sh {BASE}/a_a1_en_dialogue/*/ 2>/dev/null | sort -rh | head -10")
print(out)

# 12. a3_music_env
print("\n[12] a3_music_env:")
out, _ = ssh(f"ls -lhR {BASE}/a3_music_env/ 2>/dev/null | head -30")
print(out if out.strip() else "(几乎为空)")

# 13. 统计所有 .incomplete 文件大小
print("\n[13] 所有未完成下载的总大小:")
cmd = f"""
TOTAL_INC=0
for f in $(find {BASE} -name '*.incomplete' 2>/dev/null); do
    s=$(stat -c%s "$f" 2>/dev/null || echo 0)
    TOTAL_INC=$((TOTAL_INC + s))
done
echo "incomplete文件总大小: $(numfmt --to=iec $TOTAL_INC 2>/dev/null || echo ${TOTAL_INC}B)"
echo "incomplete文件数量: $(find {BASE} -name '*.incomplete' 2>/dev/null | wc -l)"
"""
out, _ = ssh(cmd, t=60)
print(out)

# 14. 读取完整下载脚本看还有什么没下
print("\n[14] 下载脚本完整计划 (剩余步骤):")
out, _ = ssh("wc -l NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/download_v15_allfix.sh 2>/dev/null; echo '---'; grep -n '^log\|^#\|STEP\|download\|hf download\|curl.*wiki\|aria2c' NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/download_v15_allfix.sh 2>/dev/null | tail -40", t=10)
print(out)

print("\n" + "=" * 70)
