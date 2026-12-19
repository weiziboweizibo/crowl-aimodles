import paramiko

NAS_IP = "REDACTED_NAS_HOST"
NAS_USER = "REDACTED_USER"
NAS_PASS = "REDACTED_PASSWORD"
FLEURS = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs/"

def ssh(cmd, t=60):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(NAS_IP, username=NAS_USER, password=NAS_PASS, timeout=t)
    i, o, e = c.exec_command(cmd, timeout=t)
    out = o.read().decode('utf-8', errors='replace')
    err = e.read().decode('utf-8', errors='replace')
    c.close()
    return out, err

print("=" * 70)
print("  正确路径扫描 + 找到可用下载工具")
print("=" * 70)

# 1. 找到aria2c的实际位置
print("\n[1] 查找aria2c二进制:")
out, _ = ssh("find NAS_VOLUME /usr /opt /home -name 'aria2c' -type f 2>/dev/null", t=30)
locations = [l for l in out.strip().split('\n') if l.strip()]
for loc in locations:
    print(f"  📍 {loc}")

# 也检查绿联的
out, _ = ssh("ls -la /proc/7748/exe 2>/dev/null", t=5)
print(f"  绿联aria2c: {out.strip()}")

# 2. 用正确路径扫描 audio/train.tar.gz
print("\n[2] 正确路径扫描 data/*/audio/train.tar.gz:")
cmd = """
OK=0; MISS=0; SMALL=0; OK_LIST=""; MISS_LIST=""; SMALL_LIST=""
for d in """ + FLEURS + """data/*/; do
    [ -d "$d" ] || continue
    lang=$(basename "$d")
    tar="${d}audio/train.tar.gz"
    if [ -f "$tar" ]; then
        s=$(stat -c%s "$tar" 2>/dev/null || echo 0)
        if [ "$s" -gt 1048576 ]; then
            OK=$((OK+1))
            OK_LIST="${OK_LIST}${lang}(${s}) "
        else
            SMALL=$((SMALL+1))
            SMALL_LIST="${SMALL_LIST}${lang}(${s}) "
        fi
    else
        MISS=$((MISS+1))
        MISS_LIST="${MISS_LIST}${lang} "
    fi
done
echo "=== 音频tar.gz统计 ==="
echo "完整(>1MB): $OK"
echo "不完整(<1MB): $SMALL"
echo "缺失: $MISS"
echo ""
if [ -n "$OK_LIST" ]; then
    echo "完整文件:"
    echo "$OK_LIST"
fi
if [ -n "$SMALL_LIST" ]; then
    echo "不完整文件:"
    echo "$SMALL_LIST"
fi
if [ -n "$MISS_LIST" ]; then
    echo "缺失语言:"
    echo "$MISS_LIST"
fi
"""
out, _ = ssh(cmd, t=120)
print(out)

# 3. 检查其他可用的下载工具
print("\n[3] 可用下载工具:")
tools_to_check = ["curl", "wget", "axel", "httpie"]
for tool in tools_to_check:
    out, _ = ssh(f"which {tool} 2>/dev/null && {tool} --version 2>&1 | head -1", t=10)
    if out.strip():
        print(f"  ✅ {tool}: {out.split(chr(10))[0].strip()}")
    else:
        print(f"  ❌ {tool}: 未安装")

# 4. curl版本和功能
print("\n[4] curl详细信息:")
out, _ = ssh("curl --version | head -2", t=10)
print(f"  {out.strip()}")

# 5. 测试从hf-mirror.com下载一个大文件的可行性
print("\n[5] 测试hf-mirror大文件连接性(用Range请求):")
test_cmd = r"""
URL="https://hf-mirror.com/google/fleurs/resolve/mainDATA_ROOT/af_za/audio/train.tar.gz"
echo "测试URL: $URL"
# 先获取头部信息看文件大小
HEADERS=$(curl -sI --connect-timeout 10 --max-time 15 "$URL" 2>/dev/null)
SIZE=$(echo "$HEADERS" | grep -i content-length | awk '{print $2}' | tr -d '\r')
CODE=$(echo "$HEADERS" | head -1 | awk '{print $2}')
echo "HTTP状态: $CODE"
echo "文件大小: $(numfmt --to=iec $SIZE 2>/dev/null || echo ${SIZE}B)"
# 测试前1MB下载速度
SPEED=$(curl -o /dev/null -r 0-1048575 --connect-timeout 10 --max-time 20 -w '%{speed_download}' "$URL" 2>/dev/null)
echo "速度测试(前1MB): ${speed} bytes/s"
"""
out, _ = ssh(test_cmd, t=40)
print(out)

# 6. 统计当前FLEURS各子目录大小
print("\n[6] FLEURS子目录分布:")
out, _ = ssh(f"du -sh {FLEURS}*/ 2>/dev/null | sort -rh | head -15", t=30)
print(out)

print("\n" + "=" * 70)
