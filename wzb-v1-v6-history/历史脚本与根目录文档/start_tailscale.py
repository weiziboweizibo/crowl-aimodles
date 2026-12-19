import subprocess

def ssh21(cmd, timeout=30):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip(), r.stderr.strip()

print("启动 Tailscale 并认证...\n")

# tailscale up 会输出一个URL让用户在浏览器中授权
out, err = ssh21('tailscale up 2>&1', timeout=30)
print(f"STDOUT:\n{out}")
if err:
    print(f"\nSTDERR:\n{err}")
