import paramiko

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=30):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

print("=" * 80)
print("📁 检查实际目录结构")
print("=" * 80)

out, _ = run(r'''
echo "=== 基础目录 ==="
ls -la NAS_VOLUME/科研素材/v42_infinite_dataset/ 2>/dev/null | head -20

echo ""
echo "=== raw 目录下的内容 ==="
ls -la NAS_VOLUME/科研素材/v42_infinite_dataset/raw/ 2>/dev/null | head -30

echo ""
echo "=== raw/raw 目录 ==="
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/raw/* 2>/dev/null | sort -rh | head -20
''')
print(out)

print("\n" + "=" * 80)
print("🔍 搜索大型目录 (>1GB)")
print("=" * 80)
out, _ = run(r'''
find NAS_VOLUME/科研素材/v42_infinite_dataset -type d -exec du -sh {} \; 2>/dev/null | sort -rh | head -30
''')
print(out)

client.close()
