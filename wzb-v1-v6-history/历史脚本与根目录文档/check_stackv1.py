import paramiko, time

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=30):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

out, err = run(r'''
export PATH="$HOME/.local/bin:$PATH"
export HF_ENDPOINT=https://hf-mirror.com

echo "=== The Stack v1: dry-run (fast) ==="
timeout 20 hf download bigcode/the-stack --repo-type dataset \
    --local-dir /tmp/test_stack_v1 --dry-run 2>&1 | tail -15

echo ""
echo "=== List repo files (top-level) ==="
python3 -c "
from huggingface_hub import list_repo_files
files = list_repo_files('bigcode/the-stack', repo_type='dataset')
print(f'Total: {len(files)} files')
dirs = {}
for f in files:
    d = f.split('/')[0] if '/' in f else f
    dirs[d] = dirs.get(d, 0) + 1
for d, c in sorted(dirs.items(), key=lambda x: -x[1]):
    print(f'  {d}/ : {c} files')
" 2>&1
''')
print(out)
client.close()
