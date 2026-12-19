import paramiko, time

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=120):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

R = 'NAS_VOLUME/科研素材/v42_infinite_dataset/raw'
LOGS = 'NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts'

cmd = r'''
echo "╔══════════════════════════════════════════════════════════╗"
echo "║         V14 全数据集下载状态报告                          ║"
echo "╚══════════════════════════════════════════════════════════╝"

echo ""
echo "========== 1. 后台进程状态 =========="
echo "curl (Wikipedia): $(ps aux | grep 'curl.*wiki' | grep -v grep | wc -l) 个运行中"
echo "hf download:      $(ps aux | grep 'hf download' | grep -v grep | wc -l) 个运行中"
echo ""
echo "HF 进程详情:"
ps aux | grep 'hf download' | grep -v grep | awk '{printf "  PID=%s CMD=%.70s\n",$2,$11" "$12" "$13}'
echo ""

echo "========== 2. Phase-A 音频数据 =========="
for d in a_a1_zh_dialogue a_a1_en_dialogue a_a1_multi_dialogue a2_tts_parallel a3_music_env; do
    if [ -d "''' + R + '''/$d" ]; then
        sz=$(du -sh "''' + R + '''/$d" 2>/dev/null | awk '{print $1}')
        fc=$(find "''' + R + '''/$d" -type f 2>/dev/null | wc -l)
        echo "  $d : $sz ($fc files)"
    else
        echo "  $d : [NOT CREATED]"
    fi
done

echo ""
echo "  Phase-A 大文件详情 (>1GB):"
find ''' + R + '''/a_* -type f -size +1073741824 2>/dev/null | while IFS= read -r f; do
    sz=$(stat -c%s "$f")
    has_aria2=""
    [ -f "$f.aria2" ] && has_aria2=" [DOWNLOADING]"
    mod=$(stat -c%y "$f" | cut -d. -f1)
    printf "%10d MB  %s%s\n" $((sz/1048576)) "$(basename "$f")" "$has_aria2"
done | sort -rn | head -20

echo ""
echo "========== 3. Phase-B 文本数据 =========="
echo "  b_text 总量: $(du -sh ''' + R + '''/b_text 2>/dev/null)"
echo ""
echo "  Wikipedia dumps (>10MB):"
ls -lhS ''' + R + '''/b_text/wiki_*.bz2 2>/dev/null | head -15 || echo "(none >10MB)"
echo ""
echo "  HF文本数据集:"
for ds in hplt_3.0 wikitext103 c4; do
    if [ -d "''' + R + '''/b_text/$ds" ]; then
        sz=$(du -sh "''' + R + '''/b_text/$ds" 2>/dev/null | awk '{print $1}')
        fc=$(find "''' + R + '''/b_text/$ds" -type f 2>/dev/null | wc -l)
        echo "  $ds : $sz ($fc files)"
    else
        echo "  $ds : [NOT STARTED]"
    fi
done

echo ""
echo "========== 4. Phase-C 代码数据 =========="
for ds in the_stack_v1 refinecode codeparrot codealpaca humaneval apps; do
    if [ -d "''' + R + '''/c_code/$ds" ]; then
        sz=$(du -sh "''' + R + '''/c_code/$ds" 2>/dev/null | awk '{print $1}')
        fc=$(find "''' + R + '''/c_code/$ds" -type f 2>/dev/null | wc -l)
        extra=""
        if [ "$ds" = "the_stack_v1" ] && [ -d "''' + R + '''/c_code/$dsDATA_ROOT" ]; then
            langs=$(ls "''' + R + '''/c_code/$dsDATA_ROOT/" 2>/dev/null | wc -l)
            extra=" ($langs languages)"
        fi
        echo "  $ds : $sz ($fc files)$extra"
    else
        echo "  $ds : [NOT STARTED]"
    fi
done

echo ""
echo "========== 5. Phase-D 方言数据 =========="
for ds in commonvoice fleurs cantonese_asr chuan; do
    if [ -d "''' + R + '''/d_dialects/$ds" ]; then
        sz=$(du -sh "''' + R + '''/d_dialects/$ds" 2>/dev/null | awk '{print $1}')
        fc=$(find "''' + R + '''/d_dialects/$ds" -type f 2>/dev/null | wc -l)
        echo "  $ds : $sz ($fc files)"
    else
        echo "  $ds : [NOT STARTED]"
    fi
done

echo ""
echo "========== 6. 实时速度测试(30秒) =========="
T1=$(date +%s)
TOTAL1=0
for f in $(find ''' + R + ''' -type f 2>/dev/null); do
    sz=$(stat -c%s "$f" 2>/dev/null || echo 0)
    TOTAL1=$((TOTAL1+sz))
done
echo "  T0: $((TOTAL1/1073741824)) GB"
sleep 30
T2=$(date +%s)
TOTAL2=0
for f in $(find ''' + R + ''' -type f 2>/dev/null); do
    sz=$(stat -c%s "$f" 2>/dev/null || echo 0)
    TOTAL2=$((TOTAL2+sz))
done
DIFF=$((TOTAL2-TOTAL1))
ELAPSED=$((T2-T1))
if [ $DIFF -gt 1048576 ]; then
    BPS=$((DIFF/ELAPSED))
    MBPS=$((BPS/1048576))
    echo "  T1: $((TOTAL2/1073741824)) GB"
    echo "  GROWTH: +$((DIFF/1048576)) MB / ${ELAPSED}s"
    echo "  SPEED: ~${MBPS} MB/s (real disk write)"
else
    echo "  T1: $((TOTAL2/1073741824)) GB"
    echo "  GROWTH: 0 MB / ${ELAPSED}s (STALLED!)"
fi

echo ""
echo "========== 7. 最近活跃文件(2min内修改, >10MB) =========="
find ''' + R + ''' -type f -mmin -2 -size +10485760 2>/dev/null | while IFS= read -r f; do
    sz=$(stat -c%s "$f")
    printf "%10d MB  %s\n" $((sz/1048576)) "$(echo $f|sed 's|''' + R + '''/||')"
done | sort -rn | head -15

echo ""
echo "========== 8. 错误日志摘要 =========="
echo "--- Wiki errors ---"
grep -i "error\|fail\|denied\|refused\|403\|404" ''' + LOGS + '''/wiki_en.log 2>/dev/null | tail -3 || echo "(clean)"
echo "--- HF errors ---"
grep -i "error\|fail\|denied\|access" ''' + LOGS + '''/aria2_v14_hf.log 2>/dev/null | tail -5 || echo "(clean)"

echo ""
df -h NAS_VOLUME | tail -1
echo "DONE"
'''

out, err = run(cmd)
print(out)
client.close()
