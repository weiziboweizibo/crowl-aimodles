import paramiko

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=30):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

print("=" * 80)
print("🧪 在NAS上测试HF repo ID是否有效")
print("=" * 80)

repos_to_test = [
    # (repo_id, 描述)
    ("codeparrot/codeparrot", "CodeParrot"),
    ("codeparrot/codeparrot-clean", "CodeParrot Clean"),
    ("codeparrot/codeparrot-train", "CodeParrot Train"),
    ("humaneval/humaneval", "HumanEval (humaneval组织)"),
    ("openai/human_eval", "HumanEval (openai)"),
    ("bigbench/benchmark", "BigBench (包含APPS?)"),
    ("code_x_pile/cantonese_asr", "Cantonese ASR (替代)"),
    ("TencentGameAI/RefineCode", "RefineCode (腾讯)"),
]

for repo, desc in repos_to_test:
    print(f"\n测试: {desc}")
    print(f"  Repo: {repo}")
    out, err = run(f'''
export PATH="$HOME/.local/bin:$PATH"
export HF_ENDPOINT=https://hf-mirror.com
hf download "{repo}" --repo-type dataset --dry-run 2>&1 | head -5
echo "EXIT_CODE=$?"
''')
    if "not found" in out.lower() or "error" in out.lower():
        print(f"  ❌ 失败: {out[:100]}")
    elif "exit_code=0" in out.lower() or "fetching" in out.lower():
        print(f"  ✅ 有效!")
    else:
        print(f"  📝 结果: {out[:150]}")

client.close()
