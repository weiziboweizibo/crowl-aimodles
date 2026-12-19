import subprocess
import time

print("=" * 60)
print("分步测试: NAS连通性 + tar管道", time.strftime('%H:%M:%S'))
print("=" * 60)

# Step 1: 简单SSH测试
print("\n--- Step 1: 测试.21到NAS的SSH ---")
step1 = r'ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 REDACTED_USER@REDACTED_NAS_HOST "echo SSH_OK && hostname && whoami" 2>&1'
r1 = subprocess.run(
    ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
     '-o', 'ConnectTimeout=20', 'REDACTED_USER@REDACTED_GPU_HOST', step1],
    capture_output=True, text=True, timeout=30
)
print(r1.stdout.strip())
if r1.stderr.strip():
    for l in r1.stderr.split('\n'):
        if l.strip() and 'warning' not in l.lower() and 'permanently' not in l.lower():
            print(f"  [err] {l}")

# Step 2: 检查NAS上raw目录
print("\n--- Step 2: NAS raw目录信息 ---")
step2 = r'''ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 REDACTED_USER@REDACTED_NAS_HOST "du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/ && ls NAS_VOLUME/科研素材/v42_infinite_dataset/raw/ | head -15" 2>&1'''
r2 = subprocess.run(
    ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
     '-o', 'ConnectTimeout=20', 'REDACTED_USER@REDACTED_GPU_HOST', step2],
    capture_output=True, text=True, timeout=30
)
print(r2.stdout.strip())

# Step 3: 小规模tar管道测试 (只列出一个子目录的内容)
print("\n--- Step 3: 小规模tar测试(只传输文件列表) ---")
step3 = r'''
set -e
mkdir -p DISK_ROOT/v42_dataset_raw
# 测试: 用tar列出文件而不是实际传输
ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 REDACTED_USER@REDACTED_NAS_HOST \
    "cd NAS_VOLUME/科研素材/v42_infinite_dataset/raw && tar cf - --list a_a1_zh_dialogue/" 2>&1 | head -5
echo "--- tar list测试完成 ---"
'''
r3 = subprocess.run(
    ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
     '-o', 'ConnectTimeout=30', 'REDACTED_USER@REDACTED_GPU_HOST', step3],
    capture_output=True, text=True, timeout=60
)
print(r3.stdout.strip())
if r3.stderr.strip():
    for l in r3.stderr.split('\n'):
        if l.strip() and 'warning' not in l.lower():
            print(f"  [err] {l}")

print(f"\n{'='*60}")
print("分步测试完成", time.strftime('%H:%M:%S'))
