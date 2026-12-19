import paramiko
import time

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

print("=== 验证下载是否成功启动 ===\n")

# 1. 日志文件
out, _ = ssh("cat NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/full_download.log 2>/dev/null | tail -30")
print("[日志] full_download.log:")
print(out if out.strip() else "(空/不存在)")

# 2. Python进程
print("\n[进程] Python下载进程:")
out, _ = ssh("ps aux | grep '[p]ython' | grep -v grep | awk '{printf \"PID=%s CPU=%s%% CMD=%.80s\\n\",$2,$3,$11,$12,$13}'")
if out.strip():
    print(out)
else:
    print("  (无Python进程)")

# 3. curl进程
print("\n[进程] curl进程:")
out, _ = ssh("ps aux | grep '[c]url' | grep -v grep | head -10")
if out.strip():
    print(out)
else:
    print("  (无)")

# 4. 各数据集目录大小变化(对比启动前)
print("\n[大小] 各数据集当前大小:")
out, _ = ssh("du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/b_text/*/ NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/*/ NAS_VOLUME/科研素材/v42_infinite_dataset/raw/a2_tts_parallel/*/ NAS_VOLUME/科研素材/v42_infinite_dataset/raw/d_dialects/*/ 2>/dev/null | sort -rh")
print(out)

# 5. 网络活动
print("\n[网络] 活跃连接数:")
out, _ = ssh("ss -tnp state established | wc -l")
print(f"  ESTABLISHED连接: {out.strip()}")

# 6. 磁盘
print("\n[磁盘]")
out, _ = ssh("df -h NAS_VOLUME/ | tail -1; echo '---'; du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/ 2>/dev/null")
print(out)

# 7. 检查各个hf_*.log
print("\n[HF日志] 各数据集下载日志:")
out, _ = ssh("ls -lt NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/hf_*.log 2>/dev/null | head -15")
if out.strip():
    for line in out.strip().split('\n')[:10]:
        print(f"  {line}")
else:
    print("  (尚无HF日志生成)")
