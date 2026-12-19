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

print("=" * 70)
print("  NAS当前活动进程 & 带宽占用诊断")
print("=" * 70)

# 1. 所有活跃的网络相关进程
print("\n[1] 活跃下载/网络进程 (CPU>0%或网络相关):")
out, _ = ssh("""ps aux --sort=-pcpu | awk 'NR<=1 || $3>0.0 || $11~/curl|wget|aria2|python|hf|download|scp|rsync|git/{printf "%5s %5s %%CPU %5s %%MEM %8s RSS %s\n", $2, $3, $4, $6, $11, $12}'""", t=15)
print(out if out.strip() else "(无高CPU进程)")

# 2. 更详细: 找所有可能下载的进程
print("\n[2] 所有可能的下载进程:")
out, _ = ssh(r"""ps aux | grep -E 'curl|wget|aria2|python.*download|hf |download_v15|scp' | grep -v grep""", t=10)
if out.strip():
    print(out)
else:
    print("(无)")

# 3. 检查网络连接状态
print("\n[3] 当前对外TCP连接(下载类):")
out, _ = ssh("""ss -tnp | grep ESTAB | grep -E '(hf-mirror|huggingface|http)' | head -20""", t=10)
if out.strip():
    print(out)
else:
    print("(无huggingface连接)")

# 4. 网络接口流量统计
print("\n[4] 网络接口实时流量:")
out, _ = ssh("cat /proc/net/dev | grep eth0; sleep 2; cat /proc/net/dev | grep eth0", t=15)
lines = out.strip().split('\n')
if len(lines) >= 2:
    print(f"  T+0: {lines[0].strip()}")
    print(f"  T+2: {lines[1].strip()}")
    # 计算差值
    try:
        p0 = [int(x) for x in lines[0].split()[1:]]
        p1 = [int(x) for x in lines[1].split()[1:]]
        rx_delta = (p1[0] - p0[0]) / 2  # bytes per second receive
        tx_delta = (p1[8] - p0[8]) / 2  # bytes per second transmit
        print(f"  ↓ 接收: {rx_delta/1024:.1f} KB/s ({rx_delta/1048576:.2f} MB/s)")
        print(f"  ↑ 发送: {tx_delta/1024:.1f} KB/s")
    except:
        pass
else:
    print(out)

# 5. 检查download_v15脚本状态(之前看到它在跑Wikipedia)
print("\n[5] download_v15_allfix.sh 进程:")
out, _ = ssh(r"""ps aux | grep download_v15 | grep -v grep""")
if out.strip():
    print(out)
    # 查看它在下载什么
    out2, _ = ssh("""ls -lht /REDACTED_HOME/*.sh 2>/dev/null | head -3; cat /REDACTED_HOME/download_v15_allfix.sh 2>/dev/null | head -20 || echo "(脚本不在home)" """, t=10)
    print(out2)
else:
    print("(未运行)")

# 6. 检查是否有其他大目录在增长(可能是其他数据集在下载)
print("\n[6] 科研素材目录下各数据集大小(找正在增长的):")
out, _ = ssh("du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/*/ 2>/dev/null | sort -rh | head -15", t=60)
print(out)

# 7. 检查最近修改的大文件
print("\n[7] 最近10分钟修改过的大文件(可能正在写入):")
out, _ = ssh("find NAS_VOLUME/科研素材/ -type f -mmin -10 -size +10M -ls 2>/dev/null | head -15", t=30)
if out.strip():
    print(out)
else:
    print("(无)")

# 8. 系统负载
print("\n[8] 系统负载:")
out, _ = ssh("uptime; free -h | head -2", t=5)
print(out)

# 9. FLEURS完整性最终确认
print("\n[9] FLEURS完整性与官方对比:")
check_cmd = r"""
FLEURS="NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/fleurs"
echo "=== 目录结构 ==="
ls -la "$FLEURS" 2>/dev/null
echo ""
echo "=== data/ 下语言数 ==="
ls -d "$FLEURS"DATA_ROOT/*/ 2>/dev/null | wc -l
echo "=== parquet-data/ 内容 ==="
ls "$FLEURS"/parquet-data/ 2>/dev/null | head -10
echo "=== 总大小 ==="
du -sh "$FLEURS" 2>/dev/null
"""
out, _ = ssh(check_cmd, t=30)
print(out)

print("\n" + "=" * 70)
