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

echo "=== Test which code datasets are downloadable (no approval needed) ==="

for repo in \
    "bigcode/starcoderdata" \
    "bigcode/the-stack" \
    "togethercomputer/RedPajama-Data-1T" \
    "EleutherAI/pile" \
    "mlabonne/code-benchmarks" \
    "openai/humaneval" \
    "apps-codegen/apps" \
    "loubnabob/codeparrot" \
    "SkyPilot/codealpaca" \
    "NLP-BLOOM/refinecode" \
    "microsoft/CodeXGLUE" \
    "google-research-datasets/gemma_code" \
    "Salesforce/codet5" \
    "ibm/stack-exchange-pairs" \
    "nampnl-ai/leetcode-solutions" \
    "ArmelR/bigcode-the-stack-v1.2"; do
    echo "--- Testing: $repo ---"
    timeout 15 hf download "$repo" --repo-type dataset \
        --local-dir "/tmp/test_hf_$(echo $repo | tr '/' '_')" \
        --dry-run 2>&1 | head -3
    echo "exit: $?"
    echo ""
done
''')
print(out)
client.close()
