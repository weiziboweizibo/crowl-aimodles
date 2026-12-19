import paramiko

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=30):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

print("=" * 80)
print("🔍 测试 Cantonese/Common Voice 替代方案")
print("=" * 80)

# 测试 Common Voice 17.0 的粤语版本
repos_to_test = [
    ("mozilla-foundation/common_voice_17_0", "Common Voice 17.0 (整体)"),
]

for repo, desc in repos_to_test:
    print(f"\n测试: {desc}")
    print(f"  Repo: {repo}")
    
    out, err = run(f'''
export PATH="$HOME/.local/bin:$PATH"
export HF_ENDPOINT=https://hf-mirror.com
timeout 15 hf download "{repo}" --repo-type dataset --dry-run 2>&1 | grep -i "cantonese\|yue\|zh-HK\|config" | head -10
echo "EXIT_CODE=$?"
''')
    if out:
        print(f"  结果: {out[:300]}")

# 搜索其他可能的粤语数据集
print("\n" + "=" * 80)
print("🔍 搜索HuggingFace上的粤语数据集")
print("=" * 80)

out, _ = run(r'''
export PATH="$HOME/.local/bin:$PATH"
export HF_ENDPOINT=https://hf-mirror.com

# 使用Python API搜索
python3 << 'PYEOF'
from huggingface_hub import HfApi
api = HfApi()

keywords = ["cantonese", "yue", "guangdong", "hongkong", "粤语"]
for kw in keywords:
    try:
        results = list(api.list_datasets(search=kw, limit=5))
        if results:
            print(f"\n搜索 '{kw}':")
            for ds in results[:3]:
                print(f"  • {ds.id} (downloads: {ds.downloads:,})")
    except Exception as e:
        pass
PYEOF
''')
print(out)

client.close()
