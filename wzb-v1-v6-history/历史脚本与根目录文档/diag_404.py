import paramiko

NAS_IP = "REDACTED_NAS_HOST"
NAS_USER = "REDACTED_USER"
NAS_PASS = "REDACTED_PASSWORD"

def ssh(cmd, t=30):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(NAS_IP, username=NAS_USER, password=NAS_PASS, timeout=t)
    i, o, e = c.exec_command(cmd, timeout=t)
    out = o.read().decode('utf-8', errors='replace')
    err = e.read().decode('utf-8', errors='replace')
    c.close()
    return out, err

print("=== 诊断The Stack 404问题 ===\n")

# 测试不同URL格式
out, _ = ssh(r"""
echo "[1] 测试Python语言(无特殊字符):"
URL1="https://hf-mirror.com/bigcode/the-stack/resolve/mainDATA_ROOT/python/train-00000-of-00001.parquet"
curl -sI --connect-timeout 10 "$URL1" | head -5
echo ""
echo "HTTP_CODE=$(curl -s -o /dev/null -w '%{http_code}' --connect-timeout 10 '$URL1')"

echo ""
echo "[2] 测试C++语言(有++):"
URL2="https://hf-mirror.com/bigcode/the-stack/resolve/mainDATA_ROOT/c%2B%2B/train-00000-of-00214.parquet"
curl -sI --connect-timeout 10 "$URL2" | head -5
echo ""
echo "HTTP_CODE=$(curl -s -o /dev/null -w '%{http_code}' --connect-timeout 10 '$URL2')"

echo ""
echo "[3] 测试原始c++(未编码):"
URL3="https://hf-mirror.com/bigcode/the-stack/resolve/mainDATA_ROOT/c++/train-00000-of-00214.parquet"
curl -sI --connect-timeout 10 "$URL3" | head -5
echo ""
echo "HTTP_CODE=$(curl -s -o /dev/null -w '%{http_code}' --connect-timeout 10 '$URL3')"

echo ""
echo "[4] 测试hf-mirror的tree API:"
curl -s --connect-timeout 15 'https://hf-mirror.com/api/datasets/bigcode/the-stack/tree/mainDATA_ROOT/python' 2>/dev/null | python3 -m json.tool 2>/dev/null | head -20

echo ""
echo "[5] 实际下载测试python文件(小文件):"
mkdir -p /tmp/ts_test
curl -k -L -o /tmp/ts_test/test_python.parquet \
    --connect-timeout 15 --max-time 60 \
    "$URL1" 2>/dev/null
ls -lh /tmp/ts_test/test_python.parquet 2>/dev/null
""", t=90)
print(out)
