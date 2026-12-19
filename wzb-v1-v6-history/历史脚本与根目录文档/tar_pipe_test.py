import subprocess
import time

print("=" * 60)
print("tar管道传输测试", time.strftime('%H:%M:%S'))
print("=" * 60)

# 先用一个小目录测试完整管道流程
test_cmd = r'''
set -e

echo "=== 准备 ==="
mkdir -p DISK_ROOT/v42_dataset_raw
df -h DISK_ROOT | tail -1

echo ""
echo "=== 小规模tar管道测试 ==="
echo "只传输一个子目录的前几层文件作为验证..."

# 用tar tf先列出文件(不实际传输)
ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 REDACTED_USER@REDACTED_NAS_HOST \
    "cd NAS_VOLUME/科研素材/v42_infinite_dataset/raw && tar cf - a_a1_zh_dialogue/" \
    | tar xf - -C DISK_ROOT/v42_dataset_raw/ 2>&1 | head -10

echo ""
echo "=== 检查结果 ==="
ls DISK_ROOT/v42_dataset_raw/ 2>/dev/null
du -sh DISK_ROOT/v42_dataset_raw/a_a1_zh_dialogue/ 2>/dev/null || echo "(空或不存在)"

echo ""
echo "✅ 小规模测试完成! 如果上面有文件, 管道工作正常"
'''

result = subprocess.run(
    ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
     '-o', 'ConnectTimeout=120', 'REDACTED_USER@REDACTED_GPU_HOST', test_cmd],
    capture_output=True, text=True, timeout=300,
    stdin=subprocess.DEVNULL
)

output = result.stdout.strip()
err = result.stderr.strip()
print(f"\n{output}")
if err:
    for l in err.split('\n'):
        if l.strip() and 'warning' not in l.lower() and 'permanently' not in l.lower() and 'host key' not in l.lower():
            print(f"  {l}")

if result.returncode == 0:
    print(f"\n{'='*60}")
    print("✅ 测试成功! 准备启动全量传输...")
