import subprocess
import time

print("=" * 65)
print("REDACTED_GPU_HOST 补充检测(网络+目录)")
print(time.strftime('%H:%M:%S'))
print("=" * 65)

# 用正确的参数格式
cmd = '''ssh -o StrictHostKeyChecking=no -o ConnectTimeout=15 REDACTED_USER@REDACTED_GPU_HOST '
echo "===CONN===";
ping -c2 -W2 REDACTED_NAS_HOST | tail -1;
ping -c2 -W3 223.5.5.5 | tail -1;
curl -sI --connect-timeout 8 https://github.com | head -1;
curl -sI --connect-timeout 8 https://hf-mirror.com | head -1;
curl -sI --connect-timeout 8 https://storage.googleapis.com | head -1;
curl -sI --connect-timeout 8 https://www.openslr.org | head -1;
curl -sI --connect-timeout 8 https://s3.amazonaws.com | head -1;
echo "===DATA_DIR===";
du -sh DATA_ROOT/* 2>/dev/null | sort -rh | head -20;
echo "===ROOT_DIR_TOP20===";
du -sh /* 2>/dev/null | sort -rh | head -20;
echo "===PORTS===";
ss -tlnp 2>/dev/null | head -25;
echo "===DONE==="
' '''

result = subprocess.run(
    ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no', 
     '-o', 'ConnectTimeout=20', 'REDACTED_USER@REDACTED_GPU_HOST',
     'echo CONN; ping -c2 -W2 REDACTED_NAS_HOST | tail -1; ping -c2 -W3 223.5.5.5 | tail -1; curl -sI --connect-timeout 8 https://github.com | head -1; curl -sI --connect-timeout 8 https://hf-mirror.com | head -1; curl -sI --connect-timeout 8 https://storage.googleapis.com | head -1; curl -sI --connect-timeout 8 https://www.openslr.org | head -1; curl -sI --connect-timeout 8 https://s3.amazonaws.com | head -1; echo DATA; du -sh DATA_ROOT/* 2>/dev/null | sort -rh | head -20; echo ROOT; du -sh /* 2>/dev/null | sort -rh | head -20; echo PORTS; ss -tlnp 2>/dev/null | head-25; echo DONE'],
    capture_output=True, text=True, timeout=120,
    stdin=subprocess.DEVNULL
)

output = result.stdout.strip()
err = result.stderr.strip()

if output:
    print(f"\n{output[:5000]}")
if err:
    err_lines = [l for l in err.split('\n') if l.strip() and 'warning' not in l.lower()]
    if err_lines:
        print(f"\n[Errors]:\n{chr(10).join(err_lines[:10])}")
