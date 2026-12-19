import paramiko
import time

NAS = "REDACTED_NAS_HOST"
USER = "REDACTED_USER"
PASS = "REDACTED_PASSWORD"
BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(NAS, username=USER, password=PASS, timeout=15)

def r(cmd, t=10):
    i, o, e = ssh.exec_command(cmd, timeout=t)
    return o.read().decode('utf-8', errors='replace').strip()

def rfast(cmd):
    """超短超时5秒"""
    try:
        i, o, e = ssh.exec_command(cmd, timeout=5)
        return o.read().decode('utf-8', errors='replace').strip()
    except:
        return "(timeout)"

print("=" * 70)
print(f"📋 真实数据验证(快速版) — {time.strftime('%H:%M:%S')}")
print("=" * 70)

# 用 ls -la 检查目录是否有内容 (比du快得多!)
print("\n📁 快速检查各目录是否有真实文件:\n")

checks = [
    # (路径, 标签, Phase)
    ("a_music/fma_large", "FMA", "A3"),
    ("a_music/jamendo_audio", "Jamendo", "A3"),
    ("a_music/musicnet", "MusicNet", "A3"),
    ("a_music/openmusic", "OpenMusic", "A3"),
    ("a_music/audioset_sl", "AudioSet", "A3"),
    ("a_music/nanomusic", "NanoMusic", "A3"),
    ("b_text/fineweb_edu", "FineWeb-Edu", "B"),
    ("b_text/fineweb", "FineWeb", "B"),
    ("b_text/c4_clean", "C4-Clean", "B"),
    ("b_text/pile_dedup", "Pile-Dedup", "B"),
    ("b_text/pile_uncopyrighted", "Pile-Uncopy", "B"),
    ("b_text/wikipedia_hf", "Wikipedia-HF", "B"),
    ("b_text/openwebtext", "OpenWebText", "B"),
    ("b_text/belle_train_2m", "Belle-2M", "B"),
    ("b_text/belle_train_05m", "Belle-05M", "B"),
    ("c_code/codeparrot_clean", "CodeParrot", "C"),
    ("c_code/sc_python", "SC-Python", "C"),
    ("c_code/codealpaca_v1", "CodeAlpaca", "C"),
    ("c_code/leetcode_contests", "LeetCode", "C"),
    ("c_code/dracula_code", "DraculaCode", "C"),
    ("c_code/codegeex_qa", "CodeGeeX-QA", "C"),
    ("d_dialects/voxpopuli", "VoxPopuli", "D"),
    ("d_dialects/fleurs_v2", "FLEURS-v2", "D"),
    ("d_dialects/commonvoice17", "CV17", "D"),
    ("d_dialects/mms_asr", "MMS-ASR", "D"),
    ("d_dialects/mms_tts", "MMS-TTS", "D"),
    ("d_dialects/wenetspeech", "WenetSpeech", "D"),
    ("d_dialects/expresso", "Expresso", "D"),
    ("d_dialects/chinese_speech_v2", "CN-Speech-v2", "D"),
    ("d_dialects/keti_korean", "KETI-Korean", "D"),
    ("d_dialects/singlish_asr", "Singlish", "D"),
    ("a2_tts_parallel/ljspeech_hf", "LJSpeech", "TTS"),
    ("a2_tts_parallel/musan_train", "MUSAN-Train", "TTS"),
    ("a2_tts_parallel/vctk_zero", "VCTK-Zero", "TTS"),
]

has_data = []
no_data = []
for path, label, phase in checks:
    full = f"{BASE}/{path}"
    # 用 ls 检查文件数 (极快)
    file_cnt = rfast(f"find '{full}' -maxdepth 1 -type f 2>/dev/null | wc -l")
    # 取第一个文件大小判断
    first_file = rfast(f"find '{full}' -maxdepth 2 -type f -size +1M 2>/dev/null | head -1")
    
    try:
        fc = int(file_cnt) if file_cnt not in ["(timeout)", ""] else 0
    except:
        fc = 0
    
    has_big = bool(first_file) and first_file != "(timeout)" and len(first_file) > 5
    
    if fc > 5 or has_big:
        # 有数据
        sz_hint = ""
        if fc > 1000:
            sz_hint = f"(>1000文件)"
        elif has_big:
            sz_hint = "(有大文件)"
        else:
            sz_hint = f"({fc}文件)"
        has_data.append((phase, label, path, sz_hint))
    else:
        no_data.append((phase, label, path))

print(f"{'Phase':<6} {'数据集':<22} {'状态':<20} {'路径'}")
print("-" * 75)

for phase, label, path, hint in sorted(has_data, key=lambda x: x[0]):
    print(f"{phase:<6} {label:<22} ✅ {hint:<20} {path}")

for phase, label, path in sorted(no_data, key=lambda x: (x[0], x[1])):
    print(f"{phase:<6} {label:<22} ⬚ {'空或极少':<20} {path}")

# 统计
phases = {}
for phase, label, path, hint in has_data:
    phases[phase] = phases.get(phase, 0) + 1
for phase, label, path in no_data:
    phases[phase] = phases.get(phase, 0)

# 磁盘+进程
disk = r("df -h NAS_VOLUME/ | tail -1")
print(f"\n💾 {disk}")
print("\n🔄 活跃进程:")
procs = r("ps aux | grep 'dl_' | grep python3 | grep -v grep | wc -l")
active_detail = r("ps aux | grep 'dl_' | grep python3 | grep -v grep")
print(f"   总数: {procs}")
if active_detail:
    for line in active_detail.split('\n'):
        parts = line.split()
        if len(parts) >= 11:
            print(f"   🔄 {parts[11].split('/')[-1].replace('dl_','').replace('.py','')}")

# 总结
print(f"\n{'='*70}")
print(f"📊 总结:")
print(f"   ✅ 有数据: {len(has_data)} 个目录")
print(f"   ⬚ 空/无数据: {len(no_data)} 个目录")
print(f"   🔄 正在下载: {procs} 个进程")
print(f"{'='*70}")

ssh.close()
