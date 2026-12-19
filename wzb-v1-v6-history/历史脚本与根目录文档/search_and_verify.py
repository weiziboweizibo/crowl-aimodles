import paramiko
import time

NAS = "REDACTED_NAS_HOST"
USER = "REDACTED_USER"
PASS = "REDACTED_PASSWORD"

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(NAS, username=USER, password=PASS, timeout=15)

def r(cmd, t=20):
    try:
        i, o, e = ssh.exec_command(cmd, timeout=t)
        return o.read().decode('utf-8', errors='replace').strip()
    except Exception as ex:
        return f"ERR:{ex}"

print("=" * 70)
print("🔍 搜索 + 实际下载测试 — 找真正可用的无认证数据集")
print(f"时间: {time.strftime('%H:%M:%S')}")
print("=" * 70)

# ===== 搜索策略: 用list_datasets找候选，然后逐个测试snapshot_download(3秒超时) =====

search_categories = [
    ("音乐/音频", ["music audio", "sound", "audio classification", "environmental sound", "singing voice"]),
    ("代码", ["code instruction", "python code", "code generation", "programming", "code dataset"]),
    ("TTS/语音合成", ["text to speech", "speech synthesis", "tts dataset", "voice cloning"]),
    ("方言/多语言ASR", ["multilingual speech", "low resource speech", "accent speech", "dialect"]),
]

all_candidates = []

for cat_name, queries in search_categories:
    print(f"\n--- 搜索: {cat_name} ---")
    
    for query in queries[:2]:
        py = (
            'from huggingface_hub import list_datasets\n'
            'try:\n'
            f'  r=list(list_datasets(search="{query}", limit=8, dataset_type="dataset"))\n'
            '  for x in r: print(x.id)\n'
            'except Exception as e: print("ERR:"+str(e)[:60])\n'
        )
        result = r(f'/usr/bin/python3 -c "{py}" 2>&1')
        
        if result and "Traceback" not in result and "ERR:" not in result:
            for line in result.split('\n'):
                repo_id = line.strip()
                if repo_id and len(repo_id) > 3:
                    all_candidates.append((repo_id, cat_name))

# 去重
seen = set()
unique_candidates = []
for repo, cat in all_candidates:
    if repo not in seen:
        seen.add(repo)
        unique_candidates.append((repo, cat))

print(f"\n共找到 {len(unique_candidates)} 个候选repo")

# ===== 关键步骤: 实际测试每个repo能否真的下载到文件! =====
print("\n" + "=" * 70)
print("🧪 实际下载测试 (timeout 15s per repo)...")
print("=" * 70)

usable_repos = []  # (repo_id, category, estimated_size_hint)

for idx, (repo_id, cat) in enumerate(unique_candidates):
    # 用snapshot_download测试，15秒超时
    test_py = (
        'import os,time\n'
        'os.environ["HF_ENDPOINT"]="https://hf-mirror.com"\n'
        'os.environ["HF_HUB_ENABLE_HF_TRANSFER"]="0"\n'
        'try:\n'
        '  from huggingface_hub import snapshot_download\n'
        f'  r=snapshot_download(repo_id="{repo_id}",repo_type="dataset",local_dir="/tmp/test_dl_{idx}",local_dir_use_symlinks=False,resume_download=True,max_workers=4)\n'
        '  # 检查是否有真实文件\n'
        f'  files=os.listdir("/tmp/test_dl_{idx}")\n'
        '  real=[f for f in files if not f.startswith(".")]\n'
        f'  sz=sum(os.path.getsize(os.path.join("/tmp/test_dl_{idx}",f)) for f in real)\n'
        '  print("OK:"+str(len(real))+"files,"+str(sz)+"bytes")\n'
        'except Exception as e:\n'
        '  emsg=str(e)\n'
        '  if "401" in emsg or "gated" in emsg or "auth" in emsg.lower() or "token" in emsg.lower():\n'
        '    print("AUTH_NEED")\n'
        '  elif "404" in emsg or "not found" in emsg.lower():\n'
        '    print("NOT_FOUND")\n'
        '  else:\n'
        '    print("FAIL:"+emsg[:80])\n'
    )
    
    enc_cmd = f'echo "{__import__("base64").b64encode(test_py.encode()).decode()}" | base64 -d | /usr/bin/python3 2>&1'
    
    # 直接传脚本内容太复杂，改用简单方式
    simple_test = r(
        f'cd /tmp && mkdir -p test_{idx} && timeout 15 /usr/bin/python3 -c "'
        f'import os;os.environ[\"HF_ENDPOINT\"]=\"https://hf-mirror.com\";'
        f'os.environ[\"HF_HUB_ENABLE_HF_TRANSFER\"]=\"0\";'
        f'from huggingface_hub import snapshot_download;'
        f'snapshot_download(\"{repo_id}\",\"dataset\",f\"/tmp/test_{idx}\",False,True,4);'
        f'f=[x for x in os.listdir(f\"/tmp/test_{idx}\") if not x.startswith(\".\")];'
        f's=sum(os.path.getsize(os.path.join(f\"/tmp/test_{idx}\",x)) for x in f);'
        f'print(\"OK:\"+str(len(f))+\"f,\"+str(s)+\"b\")"'
        f'" 2>&1 | tail -1'
    )
    
    if "OK:" in simple_test:
        parts = simple_test.split(":")[1]
        usable_repos.append((repo_id, cat, parts))
        icon = "✅"
    elif "AUTH_NEED" in simple_test:
        icon = "🔒"
    elif "NOT_FOUND" in simple_test:
        icon = "🔴"
    elif "FAIL" in simple_test:
        short = simple_test.split("FAIL:")[-1][:50] if "FAIL:" in simple_test else "?"
        icon = f"❌({short})"
    else:
        # 可能超时了
        icon = "⏱️"
    
    print(f"  [{idx+1:2d}] {icon} {cat:12s} {repo_id:50s} {simple_test[-60:] if simple_test else ''}")
    
    # 清理测试目录
    r(f"rm -rf /tmp/test_{idx} 2>/dev/null")

# ===== 输出最终可用列表 =====
print(f"\n{'='*70}")
print(f"✅ 可直接下载(无认证): {len(usable_repos)} 个")
print(f"{'='*70}")

if usable_repos:
    for repo, cat, info in usable_repos:
        print(f"  📦 {repo:50s} [{cat}] {info}")

disk = r("df -h NAS_VOLUME/ | tail -1")
print(f"\n💾 {disk}")

ssh.close()
