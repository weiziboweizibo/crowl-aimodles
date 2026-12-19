import paramiko
import sys

NAS = "REDACTED_NAS_HOST"
USER = "REDACTED_USER"
PASS = "REDACTED_PASSWORD"
BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset"

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(NAS, username=USER, password=PASS, timeout=15)

def run(cmd):
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=30)
    out = stdout.read().decode('utf-8', errors='replace')
    err = stderr.read().decode('utf-8', errors='replace')
    return out.strip(), err.strip()

print("=" * 70)
print("v42_infinite_dataset 顶层目录大小:")
print("=" * 70)
o, e = run(f"du -sh {BASE}/*/ 2>/dev/null | sort -rh")
print(o if o else "(empty)")

print("\n" + "=" * 70)
print("raw/ 子目录详情:")
print("=" * 70)
o, e = run(f"ls -la {BASE}/raw/ 2>/dev/null | head -60")
print(o if o else "(not found)")

print("\n" + "=" * 70)
print("各Phase子目录大小:")
print("=" * 70)
for d in ["a_audio", "b_text", "c_code", "d_dialects"]:
    o, e = run(f"du -sh {BASE}/{d}/*/ 2>/dev/null | sort -rh | head -20")
    print(f"\n--- {d}/ ---")
    print(o if o or e else "(empty or not found)")

print("\n" + "=" * 70)
print("磁盘空间:")
print("=" * 70)
o, e = run("df -h NAS_VOLUME/")
print(o)

print("\n" + "=" * 70)
print("正在运行的下载进程:")
print("=" * 70)
o, e = run("ps aux | grep python3 | grep -v grep | grep dl_")
print(o if o else "(no download processes)")

o, e = run("ps aux | grep python3 | grep -v grep")
print(o if o else "(no python3 processes)")

ssh.close()
