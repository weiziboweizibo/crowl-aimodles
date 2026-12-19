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
    try:
        i, o, e = ssh.exec_command(cmd, timeout=t)
        return o.read().decode('utf-8', errors='replace').strip()
    except:
        return "(timeout)"

def launch(repo_id, local_dir, name):
    py = 'import os,time\n'
    py += 'os.environ["HF_ENDPOINT"]="https://hf-mirror.com"\n'
    py += 'os.environ["HF_HUB_ENABLE_HF_TRANSFER"]="0"\n'
    py += f'lf="{LOGDIR}/hf_{name}.log"\n'
    py += 'def w(m):\n open(lf,"a").write(m+"\\n");print(m,flush=True)\n'
    py += f'w("[START] {name} "+time.strftime("%H:%M:%S"))\n'
    py += 'try:\n from huggingface_hub import snapshot_download\n'
    py += f' r=snapshot_download(repo_id="{repo_id}",repo_type="dataset",local_dir="{local_dir}",local_dir_use_symlinks=False,resume_download=True,max_workers=16)\n'
    py += f' w("[DONE] {name} -> "+str(r))\n'
    py += 'except Exception as ex:\n w("[ERROR] {name}: "+str(ex))\n'
    enc = base64.b64encode(py.encode()).decode()
    r(f"mkdir -p '{LOGDIR}' '{local_dir}' && echo '{enc}'|base64 -d>{LOGDIR}/dl_{name}.py&&chmod+{LOGDIR}/dl_{name}.py")
    r(f">{LOGDIR}/hf_{name}.log")
    r(f"nohup /usr/bin/python3 {LOGDIR}/dl_{name}.py>>{LOGDIR}/hf_{name}.log 2>&1&")

print("=" * 70)
print(f"🚀 全量重启 — {time.strftime('%H:%M:%S')}")
print("=" * 70)

# ====== A. 重启HF任务(用resume恢复中断的) ======
print("\n[A] 重启HF snapshot_download任务:")

hf_restart = [
    # pile_uncopyrighted 只下了7.9/10.7GB，需要resume
    ("monology/pile-uncopyrighted", f"{BASE}/b_text/pile_uncopyrighted", "pile_uncopy_resume"),
    # fleurs_v2 检查是否真的完成了
    ("google/fleurs", f"{BASE}/d_dialects/fleurs_v2", "fleurs_v2_resume"),
]

for repo, ldir, name in hf_restart:
    # 先检查现有大小
    existing = r(f"du -sb '{ldir}' 2>/dev/null | cut -f1")
    if existing and int(existing) > 107374182400:  # >100GB认为基本完成
        print(f"  ✅ {name}: 已有{int(existing)/1073741824:.0f}GB，跳过")
    else:
        launch(repo, ldir, name)
        print(f"  🔄 {name}: resume启动")

# ====== B. 补充更多高价值数据集(HF方式) ======
print("\n[B] 启动新的高价值数据集:")

new_hf = [
    # C代码补充 — 这些之前可能没成功
    ("bigcode/starcoderdata-python",       f"{BASE}/c_code/sc_python_final",     "sc_py_final"),
    ("bigcode/starcoderdata-java",         f"{BASE}/c_code/sc_java_final",       "sc_java_final"),
    ("bigcode/starcoderdata-typescript",    f"{BASE}/c_code/sc_typescript_final",  "sc_ts_final"),
    ("bigcode/starcoderdata-cpp",          f"{BASE}/c_code/sc_cpp_final",        "sc_cpp_final"),
    ("bigcode/starcoderdata-go",           f"{BASE}/c_code/sc_go_final",         "sc_go_final"),
    ("bigcode/starcoderdata-rust",         f"{BASE}/c_code/sc_rust_final",       "sc_rust_final"),
    ("bigcode/starcoderdata-ruby",         f"{BASE}/c_code/sc_ruby_final",       "sc_ruby_final"),
    ("bigcode/starcoderdata-php",          f"{BASE}/c_code/sc_php_final",        "sc_php_final"),
    ("loubnabnl/codeparrot-clean",          f"{BASE}/c_code/codeparrot_final",   "cp_final"),
    ("SkyPilot/codealpaca_v1",             f"{BASE}/c_code/ca_v1_final",         "ca_v1_final"),
    
    # A3音乐 — 用已确认能工作的repo
    ("danjacobellis/guitar_fx_audio",      f"{BASE}/a_music/guitar_fx_final",   "guitarfx_f"),
    ("AndreasGouloudis/AudioMNIST",        f"{BASE}/a_music/audio_mnist_final", "audio_mnist_f"),
    ("ashraq/esc50-split",                 f"{BASE}/a_music/esc50_final",        "esc50_f"),
    ("SilviuOprea/urban_sound_8k",         f"{BASE}/a_music/urbansound_final",   "urbansound_f"),
    ("anton-l/GSC",                       f"{BASE}/a_music/gsc_final",          "gsc_f"),
    
    # D方言补充
    ("ylacombe/expresso",                  f"{BASE}/d_dialects/expresso_final",  "expresso_f"),
    ("anthonydipuccu/RAVDESS",            f"{BASE}/d_dialects/ravdess_final",   "ravdess_f"),
    
    # TTS
    ("keithito/ljspeech_ljspeech",          f"{BASE}/a2_tts_parallel/ljspeech_final","ljspeech_f"),
    ("Matthijs/musan-train",                f"{BASE}/a2_tts_parallel/musan_train_f","musan_train_f"),
    ("csukuangfj/vctk-audio-zero-speaker", f"{BASE}/a2_tts_parallel/vctk_final",  "vctk_f"),
]

for repo, ldir, name in new_hf:
    launch(repo, ldir, name)

# ====== C. 重启wget下载(修复参数错误) ======
print("\n[C] 重启wget下载:")
wget_fixes = [
    # 原来参数有问题的，重新下
    ("UrbanSound8K", "https://github.com/karoldvl/UrbanSound8K/archive/refs/heads/master.zip",
     f"{BASE}/a_music/urbansound8k_github"),
    ("AudioMNIST", "https://github.com/AndreasGouloudis/AudioMNIST/archive/refs/heads/main.zip",
     f"{BASE}/a_music/audiomnist_github"),
    ("RAVDESS", "https://github.com/ejgabor/RAVDESS-Speech-Emotion-Recognition/archive/refs/heads/main.zip",
     f"{BASE}/a_music/ravdess_github"),
    ("LJSpeech", "https:/DATA_ROOT.keithito.com/LJSpeech-1.1.tar.bz2",
     f"{BASE}/a2_tts_parallel/ljspeech_raw"),
    ("VCTK-Corpus", "https://datashare.ed.ac.uk/bitstream/handle/10283/32135/VCTK-Corpus-0.92.zip",
     f"{BASE}/a2_tts_parallel/vctk_raw"),
    ("CMU-ARCTIC", "https://www.data.johnzhang.co/cmu_arctic/cmu_us_arctic-0.95-release.tar.bz2",
     f"{BASE}/a2_tts_parallel/cmu_arctic_raw"),
    ("AISHELL-3", "https://www.openslr.org/resources/38/data_aishell3.tar.gz",
     f"{BASE}/d_dialects/aishell3_raw"),
    ("CommonVoice13", "https://voice-prod-datasets-external.s3.amazonaws.com/common-voice/cv-corpus-13.0-2023-03-09.tar.gz",
     f"{BASE}/d_dialects/cv13_raw"),
    ("NSynth", "https://github.com/SonyAI/NSynth/archive/refs/heads/master.zip",
     f"{BASE}/a_music/nsynth_github"),
    ("AudioCaps", "https://github.com/AudioCaps/audio-capsules/archive/refs/heads/master.zip",
     f"{BASE}/a_music/audiocaps_github"),
    ("MAESTRO-piano", "https://github.com/magenta/maestro/archive/refs/heads/master.zip",
     f"{BASE}/a_music/maestro_github"),
]

for name, url, ddir in wget_fixes:
    # 检查是否已有足够数据
    existing = r(f"du -sb '{ddir}' 2>/dev/null | cut -f1")
    if existing and int(existing) > 52428800:  # >50MB
        print(f"  ✅ {name}: 已有{int(existing)/1048576:.0f}MB")
        continue
    
    r(f"rm -rf '{ddir}'/*.download '{ddir}'/*.dl '{ddir}'/*.part 2>/dev/null; mkdir -p '{ddir}'")
    pid = r(f"cd '{ddir}' && nohup wget -c -q --tries=0 --retry-connrefused "
           f"--timeout=3600 '{url}' -O '{name}.part' >/tmp/wget2_{name}.log 2>&1 & echo $!")
    if pid and pid.isdigit():
        print(f"  🚀 {name}")

# ====== 最终状态 ======
time.sleep(10)
print("\n[D] 重启后状态:")
procs = r("ps aux | grep python3 | grep -E '(dl_|ds_)' | grep -v grep | wc -l")
wg = r("ps aux | grep wget | grep -v grep | wc -l")
disk = r("df -h NAS_VOLUME/ | tail -1")
print(f"  HF+datasets进程: {procs}")
print(f"  Wget进程: {wg}")
print(f"\n💾 {disk}")

# 网络速度
s1 = r("cat /proc/net/dev | grep eth0 || head -1 /proc/net/dev")
time.sleep(3)
s2 = r("cat /proc/net/dev | grep eth0 || head -1 /proc/net/dev")
try:
    p1,p2=s1.split(),s2.split()
    if len(p1)>=10 and len(p2)>=10:
        sp=(int(p2[1])-int(p1[1]))//3
        if sp>1048576: print(f"\n🌐 ⬇️ {sp/1048576:.1f} MB/s")
except: pass

ssh.close()
print("\n✅ 全部重启完成!")
