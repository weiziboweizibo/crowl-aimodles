import paramiko

NAS_IP = "REDACTED_NAS_HOST"
NAS_USER = "REDACTED_USER"
NAS_PASS = "REDACTED_PASSWORD"

def ssh(cmd, t=90):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(NAS_IP, username=NAS_USER, password=NAS_PASS, timeout=t)
    i, o, e = c.exec_command(cmd, timeout=t)
    out = o.read().decode('utf-8', errors='replace')
    err = e.read().decode('utf-8', errors='replace')
    c.close()
    return out, err

out, _ = ssh(r"""
echo "============================================================="
echo "  📋 计划 vs 实际 对比分析"
echo "  $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================="

BASE="NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "  ║  Phase-A: A2A 核心对话音频 (计划 ~900GB)                  ║"
echo "╠══════════════════════════════════════════════════════════════╣"

echo ""
echo "--- A1: 语音对话对 (计划~400GB) ---"

# A1a: 中文普通话对话 (~200GB)
echo "A1a: 中文普通话对话 (计划200GB):"
for d in a_a1_zh_dialogue; do
    dd="$BASE/$d"
    if [ -d "$dd" ]; then
        sz=$(du -sh "$dd" 2>/dev/null | cut -f1)
        subdirs=$(ls "$dd" 2>/dev/null | head -10)
        echo "  $d: $sz"
        echo "    子目录: $subdirs"
    else
        echo "  $d: ❌ 不存在"
    fi
done

# A1b: 英文对话 (~100GB)
echo ""
echo "A1b: 英文对话 (计划100GB):"
for d in a_a1_en_dialogue; do
    dd="$BASE/$d"
    if [ -d "$dd" ]; then
        sz=$(du -sh "$dd" 2>/dev/null | cut -f1)
        subdirs=$(ls "$dd" 2>/dev/null | head -10)
        echo "  $d: $sz"
        echo "    子目录: $subdirs"
    else
        echo "  $d: ❌ 不存在"
    fi
done

# A1c/A1d: 多语言+方言
echo ""
echo "A1c/d: 多语言+方言对话 (计划100GB):"
for d in a_a1_multi_dialogue d_dialects; do
    dd="$BASE/$d"
    if [ -d "$dd" ]; then
        sz=$(du -sh "$dd" 2>/dev/null | cut -f1)
        subs=$(ls -d "$dd"/*/ 2>/dev/null | wc -l)
        echo "  $d: $sz ($subs 子目录)"
    fi
done

# A2: TTS数据
echo ""
echo "--- A2: TTS/语音-文本平行 (计划~250GB) ---"
for d in a2_tts_parallel; do
    dd="$BASE/$d"
    if [ -d "$dd" ]; then
        sz=$(du -sh "$dd" 2>/dev/null | cut -f1)
        subs=$(ls -d "$dd"/*/ 2>/dev/null | while read sd; do sn=$(basename "$sd"); ssz=$(du -sh "$sd" 2>/dev/null | cut -f1); echo "    $sn: $ssz"; done)
        echo "  $d: $sz"
        echo "$subs"
    fi
done

# A3: 音乐/环境音
echo ""
echo "--- A3: 音乐/歌声/环境音 (计划~150GB) ---"
for d in a_music a3_music_env; do
    dd="$BASE/$d"
    if [ -d "$dd" ]; then
        sz=$(du -sh "$dd" 2>/dev/null | cut -f1)
        fc=$(find "$dd" -type f 2>/dev/null | wc -l)
        echo "  $d: $sz ($fc files)"
    else
        echo "  $d: ❌ 不存在"
    fi
done

echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "  ║  Phase-B: 长文本+多语言 (计划~600GB)                   ║"
echo "╠══════════════════════════════════════════════════════════════╣"

echo ""
echo "--- B1: 中文长文本 (计划270GB) ---"
echo "  HPLT 3.0 (zh子集):"
dd="$BASE/b_text/hplt30"
if [ -d "$dd" ]; then sz=$(du -sh "$dd" 2>/dev/null | cut -f1); echo "    $sz"; else echo "    ❌ 仅元数据"; fi

echo "  Wikipedia (zh):"
wiki_zh=$(find $BASE -name 'wiki_zh*' -o -name 'wiki.zh.*' 2>/dev/null | head -5)
if [ -n "$wiki_zh" ]; then
    for f in $wiki_zh; do sz=$(stat -c%s "$f" 2>/dev/null); [ "$sz" -gt 1048576 ] && echo "    $(numfmt --to=iec $sz 2>/dev/null || echo ${sz}B) $f"; done
else
    echo "    未找到中文wiki文件"
fi

echo ""
echo "--- B2: 英文长文本 (计划180GB) ---"
echo "  HPLT 3.0 (en子集): 见hplt30"
echo "  PG-19:"
dd="$BASE/b_text/pg19"
if [ -d "$dd" ]; then
    sz=$(du -sh "$dd" 2>/dev/null | cut -f1)
    data_files=$(find "$dd"DATA_ROOT -type f -size +100K 2>/dev/null | wc -l)
    echo "    $sz (data/中有$data_files 个大文件)"
else
    echo "    ❌ 仅元数据"
fi

echo "  OpenWebText:"
dd="$BASE/b_text/openwebtext"
if [ -d "$dd" ]; then sz=$(du -sh "$dd" 2>/dev/null | cut -f1); echo "    $sz ✅"; else echo "    ❌"; fi

echo "  BookCorpus:"
dd="$BASE/b_text/bookcorpus"
if [ -d "$dd" ]; then sz=$(du -sh "$dd" 2>/dev/null | cut -f1); echo "    $sz"; else echo "    ❌ 未下载"; fi

echo "  PILE (LFS):"
dd="$BASE/b_text/pile"
if [ -d "$dd" ]; then sz=$(du -sh "$dd" 2>/dev/null | cut -f1); echo "    $sz ⚠️仅元数据(LFS)"; fi

echo "  RedPajama (LFS):"
dd="$BASE/b_text/redpajama"
if [ -d "$dd" ]; then sz=$(du -sh "$dd" 2>/dev/null | cut -f1); echo "    $sz ⚠️仅元数据(LFS)"; fi

echo ""
echo "--- B3: 多语言 (计划130GB) ---"
echo "  FLEURS (103语言ASR):"
dd="$BASE/d_dialects/fleurs"
if [ -d "$dd" ]; then sz=$(du -sh "$dd" 2>/dev/null | cut -f1); echo "    $sz ✅"; fi
echo "  VoxPopuli (多语言ASR):"
dd="$BASE/d_dialects/voxpopuli"
if [ -d "$dd" ]; then sz=$(du -sh "$dd" 2>/dev/null | cut -f1); echo "    $sz ✅"; fi
echo "  CommonVoice 17:"
dd="$BASE/d_dialects/commonvoice"
if [ -d "$dd" ]; then sz=$(du -sh "$dd" 2>/dev/null | cut -f1); echo "    $sz"; fi
echo "  FLORES (翻译基准):"
dd="$BASE/d_dialects/flores"
if [ -d "$dd" ]; then sz=$(du -sh "$dd" 2>/dev/null | cut -f1); echo "    $sz ✅"; fi

echo "  b_text 总计:"
du -sh $BASE/b_text/ 2>/dev/null

echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "  ║  Phase-C: 编程代码 (计划~350GB)                       ║"
echo "╠══════════════════════════════════════════════════════════════╣"

echo ""
echo "--- C1: The Stack v1 (计划200GB) ---"
dd="$BASE/c_code/the_stack_v1"
if [ -d "$dd" ] && [ "$(ls -A "$dd" 2>/dev/null)" ]; then
    sz=$(du -sh "$dd" 2>/dev/null | cut -f1)
    echo "  the_stack_v1: $sz ⚠️ LFS未同步(hf-mirror 404)"
else
    echo "  the_stack_v1: ❌ 已清理(空壳)"
fi
echo "  starcoderdata (替代尝试中):"
sd=$(ps aux | grep '[p]ython.*starcoder' | grep -v grep | awk '{print $2}')
[ -n "$sd" ] && echo "    进程PID=$sd 正在运行..." || echo "    未运行"

echo ""
echo "--- C2: RefineCode (计划100GB) ---"
dd="$BASE/c_code/refinecode"
if [ -d "$dd" ]; then sz=$(du -sh "$dd" 2>/dev/null | cut -f1); echo "    $sz ✅"; else echo "    ❌"; fi

echo ""
echo "--- C3: CodeParrot/CodeAlpaca (计划30GB) ---"
for d in codeparrot_clean codealpaca; do
    dd="$BASE/c_code/$d"
    if [ -d "$dd" ]; then sz=$(du -sh "$dd" 2>/dev/null | cut -f1); echo "    $d: $sz ✅"; fi
done

echo ""
echo "--- C4: APPS/GSM8K (计划20GB) ---"
for d in apps gsm8k; do
    dd="$BASE/c_code/$d"
    if [ -d "$dd" ]; then sz=$(du -sh "$dd" 2>/dev/null | cut -f1); echo "    $d: $sz ✅"; fi
done

echo ""
echo "  c_code 总计:"
du -sh $BASE/c_code/ 2>/dev/null

echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "  ║  Phase-D: 补充音频/方言 (计划~150GB)                   ║"
echo "╠══════════════════════════════════════════════════════════════╣"
echo "  已在Phase-A/D中统计(见上方的d_dialects 1.1TB)"

echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "  ║  总览                                                    ║"
echo "╠══════════════════════════════════════════════════════════════╣"
TOTAL=$(du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/ 2>/dev/null | cut -f1)
echo "  当前总量: $TOTAL (计划目标 ~2TB 原始 / 压缩后)"
df -h NAS_VOLUME/ | tail -1 | awk '{printf "  磁盘: %s/%s (%s可用)\n", $3, $2, $4}'
echo "╚══════════════════════════════════════════════════════════════╝"
""", t=90)
print(out)
