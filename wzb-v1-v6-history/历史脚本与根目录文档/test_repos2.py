import paramiko

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=30):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

print("=" * 80)
print("🧪 第二批测试")
print("=" * 80)

repos_to_test = [
    # (repo_id, 描述)
    ("openai/openai-human-eval", "HumanEval (完整名称)"),
    ("apps/apps", "APPS (简化)"),
    ("willhuang/apps", "APPS (作者)"),
    ("petercfp/apps", "APPS (另一个)"),
    ("CantoneseASR/CantoneseASR", "Cantonese ASR (大写)"),
    ("HKUST/CantoneseASR", "Cantonese ASR (港科大)"),
    ("microsoft/RefineCode", "RefineCode (微软)"),
]

for repo, desc in repos_to_test:
    print(f"\n测试: {desc}")
    print(f"  Repo: {repo}")
    out, err = run(f'''
export PATH="$HOME/.local/bin:$PATH"
export HF_ENDPOINT=https://hf-mirror.com
timeout 10 hf download "{repo}" --repo-type dataset --dry-run 2>&1 | head -3
echo "---EXIT---"
''')
    if "not found" in out.lower():
        print(f"  ❌ Not found")
    elif "fetching" in out.lower() or "downloading" in out.lower() or "error" not in out.lower()[:50]:
        print(f"  ✅ 有效!")
        print(f"     {out[:100]}")
    else:
        print(f"  📝 {out[:120]}")

client.close()
