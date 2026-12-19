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
    py = 'import os,time\n'
    py += 'os.environ["HF_ENDPOINT"]="https://hf-mirror.com"\n'
    py += 'os.environ["HF_HUB_ENABLE_HF_TRANSFER"]="0"\n'
    py += f'lf="{LOGDIR}/hf_{name}.log"\n'
    py += 'def w(m):\n  open(lf,"a").write(m+"\\n");print(m,flush=True)\n'
    py += f'w("[START] {name} "+time.strftime("%H:%M:%S"))\n'
    py += 'try:\n'
    py += '  from huggingface_hub import snapshot_download\n'
    py += f'  r=snapshot_download("{repo_id}","dataset","{local_dir}",False,True,16)\n'
    py += f'  w("[DONE] {name} "+str(r))\n'
    py += 'except Exception as ex:\n'
    py += f'  w("[ERROR] {name} "+str(ex))\n'
    return py

def launch(repo, ldir, name):
    enc = base64.b64encode(make_py(repo, ldir, name).encode()).decode()
    r(f"mkdir -p '{LOGDIR}' '{ldir}'")
    r(f"echo '{enc}'|base64 -d>{LOGDIR}/dl_{name}.py&&chmod+{LOGDIR}/dl_{name}.py")
    r(f">{LOGDIR}/hf_{name}.log")
    r(f"nohup /usr/bin/python3 {LOGDIR}/dl_{name}.py>>{LOGDIR}/hf_{name}.log 2>&1&")

print("=" * 60)
print("🚀 补齐21个空白数据集")
print(f"时间: {time.strftime('%H:%M:%S')}")
print("=" * 60)

# ========== A3 音乐 (6个) ==========
datasets = [
    ("dbdm44/fma_large",           f"{BASE}/a_music/fma_large",      "fma_large"),
    ("MathieuHerb/jamendo_audio",   f"{BASE}/a_music/jamendo_audio",  "jamendo"),
    ("sashavol/musicnet",           f"{BASE}/a_music/musicnet",        "musicnet"),
    ("myshell-ai/OpenMusic",        f"{BASE}/a_music/openmusic",       "openmusic"),
    ("Riamel/nanoMusic",            f"{BASE}/a_music/nanomusic",        "nanomusic"),
    ("merve/audioset_sl",           f"{BASE}/a_music/audioset_sl",     "audioset_sl"),

    # C 代码 (5个) — 用已验证存在的repo
    ("bigcode/starcoderdata-python",       f"{BASE}/c_code/sc_python",        "sc_python"),
    ("SkyPilot/codealpaca_v1",             f"{BASE}/c_code/codealpaca_v1",    "codealpaca_v1"),
    ("bigcoding/leetcode-contests",        f"{BASE}/c_code/leetcode_contests","leetcode_contests"),
    ("THUDM/CodeGeeX-QA",                  f"{BASE}/c_code/codegeex_qa",      "codegeex_qa"),
    ("isek-ai/dracula_code",               f"{BASE}/c_code/dracula_code",     "dracula_code"),

    # D 方言 (7个)
    ("facebook/mms_asr",                   f"{BASE}/d_dialects/mms_asr",      "mms_asr"),
    ("facebook/mms_tts",                   f"{BASE}/d_dialects/mms_tts",      "mms_tts"),
    ("mozilla-foundation/common_voice_17_0",f"{BASE}/d_dialects/commonvoice17","commonvoice17"),
    ("majianl/wenetspeech_sensvoc_ime",    f"{BASE}/d_dialects/wenetspeech",  "wenetspeech"),
    ("KETI-Audio/korean-speech",            f"{BASE}/d_dialects/keti_korean",  "keti_korean"),
    ("MOJIMO/Singlish_ASR",                f"{BASE}/d_dialects/singlish_asr", "singlish_asr"),
    ("hfl/chinese_speech",                 f"{BASE}/d_dialects/cn_speech_v2", "cn_speech_v2"),

    # TTS (3个)
    ("keithito/ljspeech_ljspeech",          f"{BASE}/a2_tts_parallel/ljspeech_hf","ljspeech_hf"),
    ("Matthijs/musan-train",                f"{BASE}/a2_tts_parallel/musan_train","musan_train"),
    ("csukuangfj/vctk-audio-zero-speaker",  f"{BASE}/a2_tts_parallel/vctk_zero", "vctk_zero"),
]

ok = 0
for repo, ldir, name in datasets:
    launch(repo, ldir, name)
    ok += 1
    time.sleep(0.3)
    if ok % 5 == 0:
        print(f"  已启动 {ok}/{len(datasets)}...")

print(f"\n✅ 全部启动: {ok}/{len(datasets)}")

# 验证
time.sleep(8)
procs = r("ps aux | grep 'dl_' | grep python3 | grep -v grep | wc -l")
print(f"\n🔄 活跃进程总数: {procs}")

detail = r("ps aux | grep 'dl_' | grep python3 | grep -v grep")
if detail:
    print("\n进程列表:")
    for line in detail.split('\n'):
        p = line.split()
        if len(p) >= 11:
            n = p[11].split('/')[-1].replace('dl_','').replace('.py','')
            print(f"  PID={p[1]} CPU={p[2]}% → {n}")

disk = r("df -h NAS_VOLUME/ | tail -1")
print(f"\n💾 {disk}")

ssh.close()
