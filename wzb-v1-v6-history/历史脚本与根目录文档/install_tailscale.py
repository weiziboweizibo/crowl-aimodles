import subprocess

def ssh21(cmd, timeout=30):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip(), r.stderr.strip()

print("=" * 55)
print("在 REDACTED_GPU_HOST 上安装 Tailscale")
print("=" * 55)

# Step 1: 检查系统环境
print("\n--- Step 1: 检查系统 ---")
out, err = ssh21('cat /etc/os-release | head -3; echo "---"; uname -r; echo "---"; which curl wget dnf yum 2>/dev/null')
print(out)

# Step 2: 安装 Tailscale
print("\n--- Step 2: 安装 Tailscale ---")
install_cmd = r'''
set -e

# Rocky Linux 9 / RHEL 9 安装方式
curl -fsSL https://tailscale.com/install.sh | sh
echo "INSTALL_RC=$?"

# 验证安装
which tailscaled tailscale 2>/dev/null && echo "BINARY_OK" || echo "BINARY_FAIL"

# 检查服务状态
systemctl status tailscaled --no-pager 2>/dev/null | head -5 || echo "SERVICE_CHECK_FAIL"
'''

out, err = ssh21(install_cmd, timeout=120)
print(out)
if err:
    for l in err.split('\n'):
        if l.strip() and 'warning' not in l.lower() and 'permanently' not in l.lower():
            print(f"  [err] {l}")
