import paramiko
import os

NAS_IP = "REDACTED_NAS_HOST"
NAS_USER = "REDACTED_USER"
NAS_PASS = "REDACTED_PASSWORD"

FLEURS_DIR = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs/"

def run_ssh(cmd, timeout=30):
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(NAS_IP, username=NAS_USER, password=NAS_PASS, timeout=timeout)
    stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout)
    out = stdout.read().decode('utf-8', errors='replace')
    err = stderr.read().decode('utf-8', errors='replace')
    client.close()
    return out, err

print("=" * 70)
print("🔍 综合诊断: aria2c下载文件位置 & 大文件完整性检查")
print("=" * 70)

# 1. 检查 /REDACTED_HOME/ 下是否有新下载的文件
print("\n【1】检查 /REDACTED_HOME/ 下的data*目录和fleurs相关文件:")
out, _ = run_ssh("ls -lah /REDACTED_HOME/ | head -40")
print(out)

# 2. 检查是否有 data 开头的目录
out, _ = run_ssh("find /REDACTED_HOME/ -maxdepth 3 -type d -name 'data*' 2>/dev/null | head -20")
if out.strip():
    print("\n找到data目录:")
    print(out)
else:
    print("\n未找到data目录")

# 3. 检查最近修改的文件(aria2c刚下载的)
print("\n【2】/REDACTED_HOME/ 下最近10分钟修改的文件:")
out, _ = run_ssh("find /REDACTED_HOME/ -type f -mmin -30 -ls 2>/dev/null | head -30")
if out.strip():
    print(out)
else:
    print("(无)")

# 4. 检查FLEURS目录总大小
print("\n【3】FLEURS目录当前状态:")
out, _ = run_ssh(f"du -sh {FLEURS_DIR} 2>/dev/null")
print(out)

# 5. 关键: 扫描所有语言的train.tar.gz是否存在及大小
print("\n【4】各语言 train.tar.gz 完整性扫描 (这是大文件!):")
cmd = f"""
echo "=== 统计train.tar.gz ==="
TOTAL_LANGS=$(find {FLEURS_DIR} -maxdepth 1 -type d | wc -l)
echo "语言目录总数: $((TOTAL_LANGS-1))"

EXIST_COUNT=0
MISSING_COUNT=0
SMALL_COUNT=0
OK_COUNT=0

for d in {FLEURS_DIR}*/; do
    lang=$(basename "$d")
    tar_file="${d}train.tar.gz"
    if [ -f "$tar_file" ]; then
        size=$(stat -c%s "$tar_file" 2>/dev/null || echo 0)
        if [ "$size" -gt 1048576 ]; then
            OK_COUNT=$((OK_COUNT+1))
        else
            SMALL_COUNT=$((SMALL_COUNT+1))
            echo "  ⚠️  ${lang}: $(numfmt --to=iec --suffix=B $size) (太小)"
        fi
        EXIST_COUNT=$((EXIST_COUNT+1))
    else
        MISSING_COUNT=$((MISSING_COUNT+1))
        echo "  ❌ ${lang}: 缺失 train.tar.gz"
    fi
done

echo ""
echo "=== 汇总 ==="
echo "存在tar.gz: $EXIST_COUNT"
echo "完整(>1MB): $OK_COUNT"
echo "不完整(<1MB): $SMALL_COUNT"
echo "缺失: $MISSING_COUNT"
"""
out, err = run_ssh(cmd, timeout=60)
print(out)

# 6. 检查parquet完整性
print("\n【5】Parquet文件完整性:")
cmd = f"""
find {FLEURS_DIR} -name '*.parquet' -exec ls -lh {{}} \\; 2>/dev/null | awk '{{print $5, $9}}' | sort -k2
"""
out, _ = run_ssh(cmd, timeout=30)
lines = out.strip().split('\n')
print(f"共 {len(lines)} 个parquet文件")
for line in lines[-10:]:
    print(f"  {line}")

# 7. 检查.incomplete文件
print("\n【6】剩余 .incomplete 文件:")
out, _ = run_ssh(f"find {FLEURS_DIR} -name '*.incomplete' -ls 2>/dev/null")
if out.strip():
    print(out)
else:
    print("(无 .incomplete 文件)")

# 8. 磁盘空间
print("\n【7】磁盘空间:")
out, _ = run_ssh("df -h NAS_VOLUME/")
print(out)

# 9. 当前网络速度测试
print("\n【8】测试hf-mirror.com连接速度:")
out, _ = run_ssh("curl -o /dev/null -w 'speed: %{speed_download} bytes/s\ntime: %{time_total}s\n' --connect-timeout 5 'https://hf-mirror.com/' 2>&1", timeout=15)
print(out)

print("\n" + "=" * 70)
print("诊断完成")
print("=" * 70)
