import paramiko
import base64
import time

NAS = "REDACTED_NAS_HOST"
USER = "REDACTED_USER"
PASS = "REDACTED_PASSWORD"
BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw"
LOGDIR = f"{BASE}/../nas_download_scripts/logs"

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
print("🔍 批量测试 — 精选候选数据集 (实际下载测试)")
print("=" * 70)

# 基于已知可用的模式精选的候选列表
# 规则: 和fineweb/c4/pile/fleurs同类型——完全公开、大规模、非gated
candidates = [
    # ===== A3 音乐/音频 — 用已验证+1MB以上文件存在的 =====
    ("danjacobellis/guitar_fx_audio", "A3音乐"),
    ("AndreasGouloudis/AudioMNIST", "A3音乐"),
    ("ashraq/esc50-split", "A3音乐"),
    ("SilviuOprea/urban_sound_8k", "A3音乐"),
    ("anthonydipuccu/RAVDESS", "A3音乐"),
    ("anton-l/GSC", "A3音乐"),
    ("mfcc007/VoxCeleb1", "A3音乐"),
    ("DiscoResearch/DiffusionAudioSet", "A3音乐"),
    ("merve/audioset_sl", "A3音乐"),
    ("agkphysics/AudioSLM", "A3音乐"),
    
    # ===== A2/TTS — 已验证能用的模式 =====
    ("keithito/ljspeech_ljspeech", "TTS"),
    ("Matthijs/musan-train", "TTS音频增强"),
    ("Matthijs/musan-valid", "TTS音频增强"),
    ("csukuangfj/vctk-audio-zero-speaker", "TTS"),
    ("Jessegicre/jvs001", "TTS日语"),
    ("JorisCos/CMU_ARCTIC_datasets", "TTS英语"),
    ("PolyAI/multilingual-text-to-speech", "TTS多语言"),
    
    # ===== C代码 — 已验证+更多公开代码数据集 =====
    ("loubnabnl/codeparrot-clean", "C代码"),
    ("SkyPilot/codealpaca_v1", "C代码指令"),
    ("mhhmm/code_alpaca_20k", "C代码指令"),
    ("open-codelabs/codexgrids", "C代码"),
    ("bigcoding/leetcode-contests", "C代码"),
    ("greffly/leetcode-solutions-python3", "C代码Python"),
    ("NTU-NLP-solution/CoT-Collection", "C代码推理"),
    ("THUDM/CodeGeeX-QA", "C代码QA"),
    ("TokenBlox/CodeLlama-Instr-Python-100K", "C代码Py指令"),
    ("isek-ai/dracula_code", "C代码"),
    ("AI4L/CodeAct-Instruct", "C代码"),
    ("Nan-Do/Code-29K", "C代码"),
    ("Vikhrmodels/CodeAssist-22K", "C代码"),
    ("glaiveai/math_instruct", "C代码数学"),
    ("NTU-NLP-solution/CodeT5-Instruct-Python", "C代码Py"),
    ("Salesforce/codet5p-770m-pl-mutual", "C代码"),
    ("Armandolim/instruction_tune_data_augmented", "C代码"),
    ("TokenBlox/CodeLlama-Instr-Java-100K", "C代码Java"),
    ("TokenBlox/CodeLlama-Instr-Javascript-100K", "C代码JS"),
    ("TokenBlox/CodeLlama-Instr-CPP-100K", "C代码CPP"),
    ("TokenBlox/CodeLlama-Instr-Golang-100K", "C代码Go"),
    
    # ===== D方言/多语言语音 =====
    ("ylacombe/expresso", "D情感语音"),
    ("ylacombe/expresso_v2", "D情感语音v2"),
    ("hfl/chinese_speech", "D中文语音"),
    ("hfl/chinese_special", "D中文特殊"),
    ("caitlinzhao/aishell3_test", "D中文ASR"),
    ("jjzhaocv/CSRC", "D中文情感"),
    ("DBD-research-group/BengaliASR", "D孟加拉语"),
    ("nguyenvulebinh/hcvdb", "D越南语"),
    ("KETI-Audio/korean-speech", "D韩语"),
    ("MOJIMO/Singlish_ASR", "D新加坡式英语"),
    ("Koreanemotion/speech_emotion_recognition", "D韩语情感"),
    ("majianl/wenetspeech_sensvoc_ime", "D中文Wenet"),
    ("yuelic/ISLP", "D低资源语言"),
    ("IMUR/korean_speech_intention", "D韩语意图"),
    
    # ===== 额外大文本(补充) =====
    ("datablations/wikitext-103-v1", "B英文WikiText"),
    ("monology/pile-uncopyrighted", "BPile无版权"),
    ("EleutherAI/the_pile_deduplicated", "BPile去重"),
    ("Malikeh1375/bookcorpus", "B英文BookCorpus"),
    ("jamescalam/real-news-text", "B英文RealNews"),
    ("danhagen/bucket-of-LLMs", "BLLM对话"),
    ("Anthropic/hh-rlhf", "BRLHF对齐"),
    ("lmsys/chatbot_arena_conversations", "B竞技场对话"),
    ("Qiskit/research_paper_abstracts_en", "B论文摘要"),
    ("nickmuchi/gutenberg-texts", "BGutenberg电子书"),
    ("sentence-transformers/nq-dataset-retrieval", "BNQ检索"),
    ("neulab/prompt_source", "BPrompt模板"),
    ("google/xtreme_sx", "B多语言XTREME"),
    ("m-a-p/OpenMathInstruct-1", "B数学指令"),
]

print(f"测试 {len(candidates)} 个候选...\n")

ok_list = []
fail_list = []

for idx, (repo_id, category) in enumerate(candidates):
    # 快速测试: snapshot_download到/tmp，10秒超时
    safe_name = repo_id.replace("/", "_").replace("-", "_")
    test_dir = f"/tmp/quick_test_{idx}"
    
    py_code = (
        'import os,sys,time\n'
        'os.environ["HF_ENDPOINT"]="https://hf-mirror.com"\n'
        'os.environ["HF_HUB_ENABLE_HF_TRANSFER"]="0"\n'
        'try:\n'
        '  from huggingface_hub import snapshot_download\n'
        f'  r=snapshot_download(repo_id="{repo_id}",repo_type="dataset",local_dir="{test_dir}",local_dir_use_symlinks=False,resume_download=True,max_workers=4)\n'
        '  fl=[os.path.join(test_dir,f) for f in os.listdir(test_dir) if not f.startswith(".")]\n'
        '  sz=sum(os.path.getsize(f) for f in fl)\n'
        '  print("OK|"+str(len(fl))+"|"+str(sz))\n'
        'except Exception as e:\n'
        '  s=str(e)\n'
        '  if "401" in s or "gated" in s or "auth" in s.lower(): print("AUTH")\n'
        '  elif "404" in s or "not found" in s.lower(): print("NF")\n'
        '  else: print("ERR|"+s[:60])\n'
    )
    
    enc = base64.b64encode(py_code.encode()).decode()
    r(f"rm -rf {test_dir} 2>/dev/null")
    result = r(f'echo "{enc}" | base64 -d | timeout 12 /usr/bin/python3 2>&1 | tail -1')
    r(f"rm -rf {test_dir} 2>/dev/null")
    
    if result.startswith("OK|"):
        parts = result.split("|")
        nfile = parts[1] if len(parts) > 1 else "?"
        sz_b = parts[2] if len(parts) > 2 else "?"
        ok_list.append((repo_id, category, nfile, sz_b))
        icon = "✅"
    elif result == "AUTH":
        fail_list.append((repo_id, category, "需认证"))
        icon = "🔒"
    elif result == "NF":
        fail_list.append((repo_id, category, "不存在"))
        icon = "🔴"
    elif result.startswith("ERR|"):
        fail_list.append((repo_id, category, result[4:50]))
        icon = "❌"
    else:
        fail_list.append((repo_id, category, f"超时/未知:{result[:30]}"))
        icon = "⏱️"
    
    print(f"  [{idx+1:2d}] {icon} {category:10s} {repo_id:48s}")

print(f"\n{'='*70}")
print(f"✅ 可下载: {len(ok_list)} 个 | ❌ 不可用: {len(fail_list)} 个")
print(f"{'='*70}")

if ok_list:
    print("\n✅ 可直接下载数据集:")
    for repo, cat, nf, sz in ok_list:
        sz_mb = int(sz) // 1048576 if sz.isdigit() else "?"
        print(f"  📦 {repo:48s} [{cat}] {nf}文件 {sz_mb}MB")

if fail_list:
    print(f"\n❌ 不可用 ({len(fail_list)}个):")
    auth_count = sum(1 for _,_,r in fail_list if "认证" in r)
    nf_count = sum(1 for _,_,r in fail_list if "存在" in r)
    print(f"  🔒 需认证: {auth_count}, 🔴 不存在: {nf_count}, ❓ 其他: {len(fail_list)-auth_count-nf_count}")

disk = r("df -h NAS_VOLUME/ | tail -1")
print(f"\n💾 {disk}")

ssh.close()
