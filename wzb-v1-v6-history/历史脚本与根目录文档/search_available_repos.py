import paramiko

NAS = "REDACTED_NAS_HOST"
USER = "REDACTED_USER"
PASS = "REDACTED_PASSWORD"

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(NAS, username=USER, password=PASS, timeout=15)

def r(cmd, t=15):
    try:
        i, o, e = ssh.exec_command(cmd, timeout=t)
        return o.read().decode('utf-8', errors='replace').strip()
    except:
        return "(timeout)"

print("=== 搜索hf-mirror上实际存在的替代数据集 ===\n")

# 用huggingface_hub的list_datasets API搜索各类别
categories = {
    "音乐": ["music", "audio", "fma", "jamendo", "freesound", "esc50", "gtzan", "audiocaps"],
    "代码": ["code", "starcoder", "codeparrot", "leetcode", "python-code", "instruct-code"],
    "方言语音": ["speech", "asr", "tts", "mms", "fleurs", "common_voice", "multilingual"],
    "TTS": ["ljspeech", "vctk", "musan", "hifi-tts", "tts"],
}

for cat_name, keywords in categories.items():
    print(f"\n--- {cat_name} ---")
    found = []
    for kw in keywords[:2]:  # 只搜前2个关键词避免太慢
        result = r(f"/usr/bin/python3 -c \"
from huggingface_hub import list_datasets
results = list(list_datasets(search='{kw}', limit=5, dataset_type='dataset'))
for r in results: print(r.id)
\" 2>&1 | head -5")
        if result and result != "(timeout)" and "Traceback" not in result:
            for line in result.split('\n'):
                if line.strip():
                    found.append(line.strip())
    
    # 去重
    seen = set()
    for f in found:
        if f not in seen:
            seen.add(f)
            print(f"  📦 {f}")

# 直接测试一些已知存在的repo
print("\n=== 直接验证已知存在的repo ===")
test_repos = [
    ("matthijs/musan-train", "MUSAN-TTS"),
    ("keithito/ljspeech_ljspeech", "LJSpeech"),
    ("anton-l/GSC", "Google Speech Commands"),
    ("DiscoResearch/DiffusionAudioSet", "Diffusion AudioSet"),
    ("merve/audioset_sl", "AudioSet SL"),
    ("ghilhot/freesound-audio-tagging-2023", "Freesound"),
    ("PolyAI/multilingual-text-to-speech", "PolyAI MTS"),
    ("ylacombe/expresso", "Expresso emotion"),
    ("csukuangfj/vctk-audio-zero-speaker", "VCTK Zero"),
    ("JorisCos/CMU_ARCTIC_datasets", "CMU ARCTIC"),
]

for repo, label in test_repos:
    check = r(f"/usr/bin/python3 -c \"
from huggingface_hub import HfApi
api = HfApi(endpoint='https://hf-mirror.com')
try:
    info = api.dataset_info(repo_id='{repo}')
    print('EXISTS')
except Exception as e:
    print('FAIL:' + str(e)[:60])
\" 2>&1 | tail -1")
    icon = "✅" if "EXISTS" in check else "❌"
    print(f"  {icon} {label:30s} {repo}: {check}")

ssh.close()
