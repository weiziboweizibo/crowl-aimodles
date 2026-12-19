import paramiko
import time

NAS = "REDACTED_NAS_HOST"
USER = "REDACTED_USER"
PASS = "REDACTED_PASSWORD"
BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(NAS, username=USER, password=PASS, timeout=15)

def r(cmd, t=15):
    i, o, e = ssh.exec_command(cmd, timeout=t)
    return o.read().decode('utf-8', errors='replace').strip()

print("=" * 70)
print(f"📋 真实数据验证 — {time.strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 70)

# 逐个检查已知大目录 (避免for循环超时)
known_big_dirs = [
    # D-方言 已知的大目录
    ("d_dialects/voxpopuli", "VoxPopuli"),
    ("d_dialects/fleurs", "FLEURS(旧)"),
    ("d_dialects/fleurs_v2", "FLEURS v2"),
    ("d_dialects/commonvoice17", "CV17"),
    ("d_dialects/mms_asr", "MMS-ASR"),
    ("d_dialects/mms_tts", "MMS-TTS"),
    ("d_dialects/wenetspeech", "WenetSpeech"),
    ("d_dialects/expresso", "Expresso"),
    ("d_dialects/chinese_speech", "Chinese Speech"),
    ("d_dialects/chinese_speech_v2", "Chinese Speech v2"),
    # C-代码 检查几个关键目录
    ("c_code/codeparrot_clean", "CodeParrot Clean"),
    ("c_code/sc_python", "Starcoderdata Python"),
    ("c_code/codexgrids", "CodexGrids"),
    ("c_code/leetcode_contests", "LeetCode"),
    ("c_code/codegeex_qa", "CodeGeeX-QA"),
    ("c_code/codellama_instr_py", "CodeLlama-Py"),
    # A-音乐
    ("a_music/fma_large", "FMA Large"),
    ("a_music/jamendo_audio", "Jamendo"),
    ("a_music/musicnet", "MusicNet"),
    ("a_music/openmusic", "OpenMusic"),
    # A-TTS
    ("a2_tts_parallel/ljspeech_hf", "LJSpeech"),
    ("a2_tts_parallel/musan_train", "MUSAN Train"),
    ("a2_tts_parallel/vctk_zero", "VCTK Zero"),
]

print("\n📏 关键目录实际大小:\n")
total_verified_gb = 0
results = []

for rel_path, label in known_big_dirs:
    full = f"{BASE}/{rel_path}"
    sz = r(f"du -sh '{full}' 2>/dev/null | cut -f1")
    if sz and sz != "0":
        results.append((label, rel_path, sz))
        print(f"  ✅ {label:25s} ({rel_path:40s}) = {sz}")
    else:
        print(f"  ⬚ {label:25s} ({rel_path:40s}) = 空/不存在")

# b_text TOP10 单独确认
print("\n📖 B-文本 TOP数据集确认:")
b_confirm = [
    ("fineweb_edu", "FineWeb-Edu"),
    ("fineweb", "FineWeb"),
    ("c4_clean", "C4 Clean"),
    ("c4", "C4"),
    ("pile_dedup", "Pile Dedup"),
    ("pile_uncopyrighted", "Pile Uncopyrighted"),
    ("cosmopedia", "Cosmopedia"),
    ("wikipedia_hf", "Wikipedia HF"),
    ("wikipedia_full", "Wikipedia CN Full"),
    ("openwebtext", "OpenWebText"),
]
for name, label in b_confirm:
    sz = r(f"du -sh '{BASE}/b_text/{name}' 2>/dev/null | cut -f1")
    if sz:
        print(f"  ✅ {label:20s} = {sz}")

# 磁盘
disk = r("df -h NAS_VOLUME/ | tail -1")
print(f"\n💾 {disk}")

# 活跃进程
print("\n🔄 活跃进程:")
procs = r("ps aux | grep 'dl_' | grep python3 | grep -v grep")
if procs:
    for line in procs.split('\n'):
        parts = line.split()
        if len(parts) >= 11:
            name = parts[11].split('/')[-1].replace('dl_','').replace('.py','')
            print(f"   🔄 {name}")

ssh.close()

print("\n" + "=" * 70)
