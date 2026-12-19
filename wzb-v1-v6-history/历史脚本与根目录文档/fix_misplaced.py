import paramiko
import os
import urllib.parse

NAS_IP = "REDACTED_NAS_HOST"
NAS_USER = "REDACTED_USER"
NAS_PASS = "REDACTED_PASSWORD"

FLEURS_DIR = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs/"

def run_ssh(cmd, timeout=60):
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(NAS_IP, username=NAS_USER, password=NAS_PASS, timeout=timeout)
    stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout)
    out = stdout.read().decode('utf-8', errors='replace')
    err = stderr.read().decode('utf-8', errors='replace')
    client.close()
    return out, err

print("=" * 70)
print("🔧 修复aria2c下载的错位文件 + 扫描大文件")
print("=" * 70)

# ===== 第一步: 统计/REDACTED_HOME/下的data%2F文件 =====
print("\n【1】统计 /REDACTED_HOME/ 下的 URL编码文件:")
out, _ = run_ssh("ls /REDACTED_HOMEDATA_ROOT%2F* 2>/dev/null | wc -l")
total_misplaced = out.strip()
print(f"  共 {total_misplaced} 个错位文件")

# 列出前几个看看格式
out, _ = run_ssh("ls /REDACTED_HOMEDATA_ROOT%2F* 2>/dev/null | head -5")
for line in out.strip().split('\n')[:5]:
    print(f"  示例: {line}")

# ===== 第二步: 用shell脚本原地解码并移动 =====
print("\n【2】移动错位文件到正确位置...")
move_cmd = r"""
MOVED=0
FAILED=0
for f in /REDACTED_HOMEDATA_ROOT%2F*; do
    [ -f "$f" ] || continue
    # 从文件名提取原始路径: data%2Faf_za%2Fdev.tsv -> data/af_za/dev.tsv
    basename_f=$(basename "$f")
    # URL解码
    decoded=$(printf '%b' "${basename_f//%/\\x}")
    # 目标路径
    target="{fleur_dir}$decoded"
    target_dir=$(dirname "$target")
    mkdir -p "$target_dir"
    if cp "$f" "$target" 2>/dev/null; then
        MOVED=$((MOVED+1))
        rm -f "$f"
    else
        FAILED=$((FAILED+1))
        echo "FAIL: $f -> $target"
    fi
done
echo "移动成功: $MOVED"
echo "移动失败: $FAILED"
""".format(fleur_dir=FLEURS_DIR)

out, err = run_ssh(move_cmd, timeout=120)
print(out)
if err.strip():
    print("STDERR:", err[:500])

# ===== 第三步: 检查是否还有残留 =====
print("\n【3】检查残留文件:")
out, _ = run_ssh("ls /REDACTED_HOMEDATA_ROOT%2F* 2>/dev/null | wc -l")
remaining = out.strip()
print(f"  剩余错位文件: {remaining}")

# ===== 第四步: 扫描train.tar.gz完整性(关键!) =====
print("\n【4】扫描各语言 train.tar.gz 完整性:")
tar_cmd = """
echo "--- train.tar.gz 状态 ---"
OK=0
MISSING=0
SMALL=0
MISSING_LIST=""

for d in """ + FLEURS_DIR + """data/*/; do
    [ -d "$d" ] || continue
    lang=$(basename "$d")
    tar="${d}train.tar.gz"
    if [ -f "$tar" ]; then
        size=$(stat -c%s "$tar" 2>/dev/null || echo 0)
        if [ "$size" -gt 1048576 ]; then
            OK=$((OK+1))
        else
            SMALL=$((SMALL+1))
            echo "SMALL: ${lang} $(numfmt --to=iec $size 2>/dev/null || echo ${size}B)"
        fi
    else
        MISSING=$((MISSING+1))
        MISSING_LIST="${MISSING_LIST} ${lang}"
    fi
done

echo ""
echo "完整(>1MB): $OK"
echo "不完整(<1MB): $SMALL"
echo "缺失: $MISSING"
if [ -n "$MISSING_LIST" ]; then
    echo "缺失语言:$MISSING_LIST"
fi
"""
out, _ = run_ssh(tar_cmd, timeout=90)
print(out)

# ===== 第五步: 检查parquet状态 =====
print("\n【5】Parquet文件状态:")
out, _ = run_ssh(f"find {FLEURS_DIR} -name '*.parquet' -exec ls -lh {{}} \\; 2>/dev/null | awk '{{print $5, $9}}'")
lines = [l for l in out.strip().split('\n') if l.strip()]
print(f"  共 {len(lines)} 个parquet文件")
for line in lines[:5]:
    print(f"  {line}")
if len(lines) > 5:
    print(f"  ... 还有 {len(lines)-5} 个")

# ===== 第六步: 检查.incomplete文件 =====
print("\n【6】.incomplete 文件:")
out, _ = run_ssh(f"find {FLEURS_DIR} -name '*.incomplete' 2>/dev/null")
inc_lines = [l for l in out.strip().split('\n') if l.strip()]
print(f"  共 {len(inc_lines)} 个")
for line in inc_lines[:10]:
    print(f"  {line}")

# ===== 第七步: 更新后总大小 =====
print("\n【7】修复后FLEURS总大小:")
out, _ = run_ssh(f"du -sh {FLEURS_DIR}")
print(f"  {out.strip()}")

# ===== 第八步: 磁盘空间 =====
print("\n【8】磁盘空间:")
out, _ = run_ssh("df -h NAS_VOLUME/ | tail -1")
print(f"  {out.strip()}")

print("\n" + "=" * 70)
