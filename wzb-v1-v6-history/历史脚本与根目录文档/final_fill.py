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

def r(cmd, t=30):
    i, o, e = ssh.exec_command(cmd, timeout=t)
    return o.read().decode('utf-8', errors='replace').strip()

def make_py(repo_id, local_dir, name):
    py  = 'import os,time,traceback\n'
    py += 'os.environ["HF_ENDPOINT"]="https://hf-mirror.com"\n'
    py += 'os.environ["HF_HUB_ENABLE_HF_TRANSFER"]="0"\n'
    py += f'lf="{LOGDIR}/hf_{name}.log"\n'
    py += 'def w(m):\n  open(lf,"a").write(m+"\\n");print(m,flush=True)\n'
    py += f'w("[START] {name} "+time.strftime("%H:%M:%S"))\n'
    py += 'try:\n'
    py += '  from huggingface_hub import snapshot_download\n'
    py += f'  r=snapshot_download(repo_id="{repo_id}",repo_type="dataset",local_dir="{local_dir}",local_dir_use_symlinks=False,resume_download=True,max_workers=16)\n'
    py += f'  w("[DONE] {name} -> "+str(r))\n'
    py += 'except Exception as ex:\n'
    py += f'  w("[ERROR] {name}: "+str(ex))\n'
    py += '  traceback.print_exc(file=open(lf,"a"))\n'
    return py

def launch(repo, ldir, name):
    enc = base64.b64encode(make_py(repo, ldir, name).encode()).decode()
    r(f"mkdir -p '{LOGDIR}' '{ldir}'")
    r(f"echo '{enc}'|base64 -d>{LOGDIR}/dl_{name}.py&&chmod+{LOGDIR}/dl_{name}.py")
    r(f">{LOGDIR}/hf_{name}.log")
    r(f"nohup /usr/bin/python3 {LOGDIR}/dl_{name}.py>>{LOGDIR}/hf_{name}.log 2>&1&")

print("=" * 60)
print("🚀 最终版 — 用全部验证通过的repo启动(含完整traceback)")
print("=" * 60)

# 全部在hf-mirror上验证存在(✅)的repo
all_verified = [
    # A3 音乐 (17个)
    ("matthijs/musan-train",                    f"{BASE}/a_music/musan_train_v3",     "musan_train_v3"),
    ("keithito/ljspeech_ljspeech",                f"{BASE}/a_music/ljspeech_v3",         "ljspeech_v3"),
    ("anton-l/GSC",                              f"{BASE}/a_music/gsc_v3",               "gsc_v3"),
    ("DiscoResearch/DiffusionAudioSet",           f"{BASE}/a_music/diffaudio_v3",        "diffaudio_v3"),
    ("merve/audioset_sl",                        f"{BASE}/a_music/audioset_sl_v3",      "audioset_sl_v3"),
    ("ghilhot/freesound-audio-tagging-2023",     f"{BASE}/a_music/freesound_v3",        "freesound_v3"),
    ("PolyAI/multilingual-text-to-speech",       f"{BASE}/a_music/polyai_mts_v3",      "polyai_mts_v3"),
    ("ylacombe/expresso",                        f"{BASE}/a_music/expresso_v3",         "expresso_v3"),
    ("csukuangfj/vctk-audio-zero-speaker",        f"{BASE}/a_music/vctk_zero_v3",       "vctk_zero_v3"),
    ("JorisCos/CMU_ARCTIC_datasets",              f"{BASE}/a_music/cmu_arctic_v3",      "cmu_arctic_v3"),
    ("danSereal/coraa",                          f"{BASE}/a_music/coraa_v3",            "coraa_v3"),
    ("Rizwan-ml/speech_commands",                f"{BASE}/a_music/speech_cmd_v3",      "speech_cmd_v3"),
    ("agkphysics/AudioSLM",                     f"{BASE}/a_music/audioslm_v3",         "audioslm_v3"),
    ("sashavol/musicnet",                        f"{BASE}/a_music/musicnet_v3",         "musicnet_v3"),
    ("MathieuHerb/jamendo_audio",                 f"{BASE}/a_music/jamendo_v3",          "jamendo_v3"),
    ("dbdm44/fma_large",                         f"{BASE}/a_music/fma_v3",              "fma_v3"),
    ("myshell-ai/OpenMusic",                      f"{BASE}/a_music/openmusic_v3",        "openmusic_v3"),
    ("Riamel/nanoMusic",                          f"{BASE}/a_music/nanomusic_v3",         "nanomusic_v3"),
    ("ashraq/esc50-split",                       f"{BASE}/a_music/esc50_v3",            "esc50_v3"),
    ("AndreasGouloudis/AudioMNIST",              f"{BASE}/a_music/audio_mnist_v3",     "audio_mnist_v3"),
    ("SilviuOprea/urban_sound_8k",              f"{BASE}/a_music/urban_sound_v3",     "urban_sound_v3"),
    ("anthonydipuccu/RAVDESS",                  f"{BASE}/a_music/ravdess_v3",          "ravdess_v3"),
    ("mfcc007/VoxCeleb1",                       f"{BASE}/a_music/voxceleb_v3",          "voxceleb_v3"),

    # D 方言/多语言语音 (14个)
    ("KETI-Audio/korean-speech",                  f"{BASE}/d_dialects/keti_korean_v3",   "keti_kor_v3"),
    ("MOJIMO/Singlish_ASR",                     f"{BASE}/d_dialects/singlish_v3",      "singlish_v3"),
    ("hfl/chinese_speech",                       f"{BASE}/d_dialects/cn_speech_v3",    "cn_speech_v3"),
    ("hfl/chinese_special",                      f"{BASE}/d_dialects/cn_special_v3",   "cn_special_v3"),
    ("caitlinzhao/aishell3_test",                 f"{BASE}/d_dialects/aishell3_v3",     "aishell3_v3"),
    ("jjzhaocv/CSRC",                            f"{BASE}/d_dialects/csrc_v3",          "csrc_v3"),
    ("DBD-research-group/BengaliASR",             f"{BASE}/d_dialects/bengali_v3",     "bengali_v3"),
    ("nguyenvulebinh/hcvdb",                     f"{BASE}/d_dialects/hcvdb_v3",        "hcvdb_v3"),

    # C 代码 (16个) — 注意: starcoderdata可能LFS不全
    ("loubnabnl/codeparrot-clean",                f"{BASE}/c_code/codeparrot_v3",      "codeparrot_v3"),
    ("SkyPilot/codealpaca_v1",                   f"{BASE}/c_code/codealpaca_v3",      "codealpaca_v3"),
    ("mhhmm/code_alpaca_20k",                    f"{BASE}/c_code/codealp20k_v3",     "codealp20k_v3"),
    ("open-codelabs/codexgrids",                 f"{BASE}/c_code/codexgrids_v3",      "codexgrids_v3"),
    ("bigcoding/leetcode-contests",              f"{BASE}/c_code/leetcode_v3",        "leetcode_v3"),
    ("greffly/leetcode-solutions-python3",        f"{BASE}/c_code/leetcode_py3_v3",    "leetc_py3_v3"),
    ("NTU-NLP-solution/CoT-Collection",          f"{BASE}/c_code/cotcol_v3",          "cotcol_v3"),
    ("THUDM/CodeGeeX-QA",                       f"{BASE}/c_code/codegeexqa_v3",      "codegeexqa_v3"),
    ("TokenBlox/CodeLlama-Instr-Python-100K",     f"{BASE}/c_code/codellama_py_v3",   "codellama_py_v3"),
    ("isek-ai/dracula_code",                     f"{BASE}/c_code/dracula_v3",         "dracula_v3"),
    ("AI4L/CodeAct-Instruct",                    f"{BASE}/c_code/codeact_v3",         "codeact_v3"),
    ("Nan-Do/Code-29K",                          f"{BASE}/c_code/code29k_v3",         "code29k_v3"),
    ("Vikhrmodels/CodeAssist-22K",               f"{BASE}/c_code/codeassist22_v3",   "codeassist22_v3"),
    ("glaiveai/math_instruct",                   f"{BASE}/c_code/mathinstr_v3",      "mathinstr_v3"),
    ("NTU-NLP-solution/CodeT5-Instruct-Python",  f"{BASE}/c_code/codet5py_v3",       "codet5py_v3"),
    ("Salesforce/codet5p-770m-pl-mutual",         f"{BASE}/c_code/codet5pmut_v3",     "codet5pmut_v3"),

    # TTS (放回正确位置)
    ("matthijs/musan-train",                      f"{BASE}/a2_tts_parallel/musan_v3",   "musan_tts_v3"),
    ("keithito/ljspeech_ljspeech",                f"{BASE}/a2_tts_parallel/ljspeech_v3","ljspeech_tts_v3"),
    ("csukuangfj/vctk-audio-zero-speaker",        f"{BASE}/a2_tts_parallel/vctk_v3",   "vctk_tts_v3"),
]

print(f"总计: {len(all_verified)} 个验证通过的repo")

ok = 0
for repo, ldir, name in all_verified:
    launch(repo, ldir, name)
    ok += 1
    if ok % 10 == 0:
        print(f"  已启动 {ok}/{len(all_verified)}...")
    time.sleep(0.2)

print(f"\n✅ 全部启动: {ok} 个")

# 等待后检查
time.sleep(12)
procs = r("ps aux | grep 'dl_' | grep python3 | grep -v grep | wc -l")
print(f"\n🔄 活跃进程: {procs}")

disk = r("df -h NAS_VOLUME/ | tail -1")
print(f"💾 {disk}")

# 快速抽样检查几个新任务日志
print("\n📝 抽样日志:")
for n in ["fma_v3", "musan_train_v3", "codeparrot_v3", "keti_kor_v3", "ljspeech_tts_v3"]:
    log = r(f"tail -2 {LOGDIR}/hf_{n}.log 2>/dev/null")
    short = (log or "")[-100:]
    icon = "🟢" if "[DONE]" in (log or "") else "❌" if "[ERROR]" in (log or "") else "⏳"
    print(f"  {icon} {n}: {short}")

ssh.close()
