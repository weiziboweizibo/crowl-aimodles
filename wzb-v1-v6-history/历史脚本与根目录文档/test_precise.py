import paramiko

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=15):
    s, o, e = client.exec_command(cmd, timeout=t)
    out = o.read().decode(errors='replace').strip()
    err = e.read().decode(errors='replace').strip()
    return out, err

print("=" * 80)
print("🧪 精确测试 (检查退出码)")
print("=" * 80)

repos_to_test = [
    ("codeparrot/codeparrot-clean", "CodeParrot Clean"),
    ("openai/openai-human-eval", "HumanEval"),
    ("openai/humaneval", "HumanEval (短名)"),
    ("apps-codegen/apps", "APPS (原始)"),
]

for repo, desc in repos_to_test:
    print(f"\n{'='*60}")
    print(f"测试: {desc}")
    print(f"Repo: {repo}")
    
    out, err = run(f'''
export PATH="$HOME/.local/bin:$PATH"
export HF_ENDPOINT=https://hf-mirror.com
hf download "{repo}" --repo-type dataset --dry-run >/dev/null 2>&1
echo "RC=$?"
''')
    
    if "RC=0" in out:
        print(f"  ✅ 有效! Repo ID正确")
    else:
        print(f"  ❌ 无效")
        # 获取详细错误
        out2, err2 = run(f'''
export PATH="$HOME/.local/bin:$PATH"
export HF_ENDPOINT=https://hf-mirror.com
hf download "{repo}" --repo-type dataset --dry-run 2>&1 | head -5
''')
        print(f"  错误: {err2[:150] if err2 else out2[:150]}")

client.close()
