import paramiko
import time
import base64

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_NAS_HOST', username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=15)

def r(cmd, timeout=30):
    try:
        i, o, e = ssh.exec_command(cmd, timeout=timeout)
        return o.read().decode('utf-8', errors='replace').strip()
    except Exception as ex:
        return f"ERR: {ex}"

BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw"
LOGDIR = f"{BASE}/../nas_download_scripts/logs"

print("=" * 70)
print("DIAGNOSIS & FIX -", time.strftime('%H:%M:%S'))
print("=" * 70)

# 1. Check why B-section didn't launch - look at error patterns
print("\n[1] 检查B段数据集日志:")
b_names = ["sc_py_final","sc_java_final","sc_ts_final","sc_cpp_final","sc_go_final",
           "sc_rust_final","sc_ruby_final","sc_php_final","cp_final","ca_v1_final",
           "guitarfx_f","audio_mnist_f","esc50_f","urbansound_f","gsc_f",
           "ravdess_f","ljspeech_f","musan_train_f","vctk_f"]

for name in b_names[:5]:
    logfile = f"{LOGDIR}/hf_{name}.log"
    out = r(f"cat '{logfile}' 2>/dev/null", timeout=5)
    if out:
        print(f"   [{name}] {out[:150]}")
    else:
        print(f"   [{name}] (无日志)")

# 2. Check if scripts exist
print("\n[2] 检查脚本文件是否存在:")
script_count = r(f"ls {LOGDIR}/dl_*.py 2>/dev/null | wc -l")
print(f"   找到 {script_count} 个下载脚本")

# 3. Check wget failures
print("\n[3] 检查wget失败原因:")
for wname in ["UrbanSound8K","LJSpeech","VCTK-Corpus"]:
    logfile = f"/tmp/wget2_{wname}.log"
    out = r(f"cat '{logfile}' 2>/dev/null", timeout=5)
    print(f"   [{wname}] {out[:150] if out else '(empty)'}")

# ====== FIX: Re-launch everything properly ======
print("\n" + "=" * 70)
print("🔧 开始修复并重新启动所有任务...")
print("=" * 70)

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
    r(f"mkdir -p '{LOGDIR}' '{local_dir}' && echo '{enc}'|base64 -d>{LOGDIR}/dl_{name}.py&&chmod +x {LOGDIR}/dl_{name}.py")
    r(f">{LOGDIR}/hf_{name}.log")
    r(f"nohup /usr/bin/python3 {LOGDIR}/dl_{name}.py>>{LOGDIR}/hf_{name}.log 2>&1&")

def launch_wget(name, url, ddir):
    r(f"rm -rf '{ddir}'/*.download '{ddir}'/*.dl '{ddir}'/*.part 2>/dev/null; mkdir -p '{ddir}'")
    # Use simpler wget command
    cmd = f"cd '{ddir}' && nohup wget --tries=50 --retry-connrefused --waitretry=3 "
    cmd += f"--timeout=600 --continue -q '{url}' -O '{name}.tar.gz' "
    cmd += f">/tmp/wget2_{name}.log 2>&1 & echo $!"
    pid = r(cmd)
    return pid

# A. Launch ALL missing HF tasks
print("\n[A] 重启所有缺失的HF数据集:")

all_hf_tasks = [
    # C代码
    ("bigcode/starcoderdata-python",       f"{BASE}/c_code/sc_python_v2",     "sc_python_v2"),
    ("bigcode/starcoderdata-java",         f"{BASE}/c_code/sc_java_v2",       "sc_java_v2"),
    ("bigcode/starcoderdata-typescript",   f"{BASE}/c_code/sc_typescript_v2", "sc_ts_v2"),
    ("bigcode/starcoderdata-cpp",          f"{BASE}/c_code/sc_cpp_v2",       "sc_cpp_v2"),
    ("bigcode/starcoderdata-go",           f"{BASE}/c_code/sc_go_v2",         "sc_go_v2"),
    ("bigcode/starcoderdata-rust",         f"{BASE}/c_code/sc_rust_v2",      "sc_rust_v2"),
    ("bigcode/starcoderdata-ruby",         f"{BASE}/c_code/sc_ruby_v2",      "sc_ruby_v2"),
    ("bigcode/starcoderdata-php",          f"{BASE}/c_code/sc_php_v2",       "sc_php_v2"),
    ("loubnabnl/codeparrot-clean",          f"{BASE}/c_code/codeparrot_v2",   "cp_v2"),
    ("SkyPilot/codealpaca_v1",             f"{BASE}/c_code/ca_v1_v2",        "ca_v1_v2"),
    
    # A音乐
    ("danjacobellis/guitar_fx_audio",      f"{BASE}/a_music/guitar_fx_v2",   "guitarfx_v2"),
    ("AndreasGouloudis/AudioMNIST",        f"{BASE}/a_music/audio_mnist_v2", "audio_mnist_v2"),
    ("ashraq/esc50-split",                 f"{BASE}/a_music/esc50_v2",       "esc50_v2"),
    ("SilviuOprea/urban_sound_8k",         f"{BASE}/a_music/urbansound_v2",  "urbansound_v2"),
    ("anton-l/GSC",                       f"{BASE}/a_music/gsc_v2",         "gsc_v2"),
    
    # D方言/TTS
    ("anthonydipuccu/RAVDESS",            f"{BASE}/d_dialects/ravdess_v2",  "ravdess_v2"),
    ("keithito/ljspeech_ljspeech",         f"{BASE}/a_tts/ljspeech_v2",     "ljspeech_v2"),
    ("Matthijs/musan-train",               f"{BASE}/a_tts/musan_train_v2",  "musan_t_v2"),
    ("csukuangfj/vctk-audio-zero-speaker", f"{BASE}/a_tts/vctk_v2",        "vctk_v2"),
]

launched = 0
for repo, ldir, name in all_hf_tasks:
    existing = r(f"du -sb '{ldir}' 2>/dev/null | cut -f1")
    if existing and int(existing) > 104857600:  # >100MB skip
        print(f"   SKIP {name}: {int(existing)/1048576:.0f}MB exists")
        continue
    try:
        launch(repo, ldir, name)
        launched += 1
        print(f"   OK {name}")
    except Exception as e:
        print(f"   FAIL {name}: {e}")

print(f"\n   HF任务已启动: {launched}")

# B. Launch all wget downloads with fixed params
print("\n[B] 重启所有wget下载:")
wget_tasks = [
    ("urbansound8k", "https://github.com/karoldvl/UrbanSound8K/archive/refs/heads/master.zip",
     f"{BASE}/a_music/wget_urbansound"),
    ("audiomnist", "https://github.com/AndreasGouloudis/AudioMNIST/archive/refs/heads/main.zip",
     f"{BASE}/a_music/wget_audiomnist"),
    ("ravdess", "https://github.com/ejgabor/RAVDESS-Speech-Emotion-Recognition/archive/refs/heads/main.zip",
     f"{BASE}/d_dialects/wget_ravdess"),
    ("ljspeech", "https:/DATA_ROOT.keithito.com/LJSpeech-1.1.tar.bz2",
     f"{BASE}/a_tts/wget_ljspeech"),
    ("vctk_corpus", "https://datashare.ed.ac.uk/bitstream/handle/10283/32135/VCTK-Corpus-0.92.zip",
     f"{BASE}/a_tts/wget_vctk"),
    ("cmu_arctic", "https://www.data.johnzhang.co/cmu_arctic/cmu_us_arctic-0.95-release.tar.bz2",
     f"{BASE}/a_tts/wget_cmu_arctic"),
    ("aishell3", "https://www.openslr.org/resources/38/data_aishell3.tar.gz",
     f"{BASE}/d_dialects/wget_aishell3"),
    ("cv13", "https://voice-prod-datasets-external.s3.amazonaws.com/cv-corpus/cv-corpus-13.0-2023-03-09.tar.gz",
     f"{BASE}/d_dialects/wget_cv13"),
    ("nsynth", "https://github.com/SonyAI/NSynth/archive/refs/heads/master.zip",
     f"{BASE}/a_music/wget_nsynth"),
    ("audiocaps", "https://github.com/AudioCaps/audio-capsules/archive/refs/heads/master.zip",
     f"{BASE}/a_music/wget_audiocaps"),
    ("maestro", "https://github.com/magenta/maestro/archive/refs/heads/master.zip",
     f"{BASE}/a_music/wget_maestro"),
]

wget_launched = 0
for name, url, ddir in wget_tasks:
    existing = r(f"du -sb '{ddir}' 2>/dev/null | cut -f1")
    if existing and int(existing) > 52428800:  # >50MB skip
        print(f"   SKIP {name}: {int(existing)/1048576:.0f}MB exists")
        continue
    pid = launch_wget(name, url, ddir)
    if pid and pid.isdigit():
        wget_launched += 1
        print(f"   OK {name} (PID={pid})")
    else:
        print(f"   FAIL {name}: no PID")

print(f"\n   Wget任务已启动: {wget_launched}")

# C. Final status after 15 seconds
print("\n[C] 等待15秒后检查状态...")
time.sleep(15)

final_py = r("ps aux | grep python3 | grep dl_ | grep -v grep | wc -l")
final_wget = r("ps aux | grep wget | grep -v grep | wc -l")
disk = r("df -h NAS_VOLUME/ | tail -1")

print(f"\n{'='*70}")
print(f"📊 最终状态:")
print(f"   Python3进程: {final_py}")
print(f"   Wget进程: {final_wget}")
print(f"   💾 磁盘: {disk}")

# Network speed
s1 = r("cat /proc/net/dev | head -3 | tail -1")
time.sleep(3)
s2 = r("cat /proc/net/dev | head -3 | tail -1")
try:
    p1,p2=s1.split(),s2.split()
    if len(p1)>=10 and len(p2)>=10:
        sp=(int(p2[1])-int(p1[1]))//3
        if sp>1048576:
            print(f"   🌐 ⬇️ {sp/1048576:.1f} MB/s")
        elif sp>1024:
            print(f"   🌐 ⬇️ {sp/1024:.1f} KB/s")
except:
    pass

ssh.close()
print(f"\n✅ 修复完成! 共启动 {launched}个HF + {wget_launched}个Wget 任务")
