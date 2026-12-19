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

python3 -c "
from huggingface_hub import HfApi
api = HfApi()
queries = [
    'wenet speech chinese',
    'hplt 3.0',
    'refinecode',
    'speechbrain musan',
]
for q in queries:
    print(f'--- {q} ---')
    try:
        results = list(api.list_datasets(search=q, limit=5))
        for r in results[:5]:
            print(f'  {r.id}')
        if not results:
            print('  (no results)')
    except Exception as ex:
        print(f'  ERR: {ex}')
    print()
" 2>&1
''')
print(out)
client.close()
