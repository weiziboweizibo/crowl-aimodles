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

def make_py_fixed(repo_id, local_dir, name):
    py  = 'import os,time\n'
    py += 'os.environ["HF_ENDPOINT"]="https://hf-mirror.com"\n'
    py += 'os.environ["HF_HUB_ENABLE_HF_TRANSFER"]="0"\n'
    py += f'lf="{LOGDIR}/hf_{name}.log"\n'
    py += 'def w(m):\n'
    py += '  open(lf,"a").write(m+"\\n")\n'
    py += '  print(m,flush=True)\n'
    py += f'w("[START] {name} "+time.strftime("%H:%M:%S"))\n'
    py += 'try:\n'
    py += '  from huggingface_hub import snapshot_download\n'
    # 关键修复: 使用关键字参数!
    py += f'  r=snapshot_download(\n'
    py += f'    repo_id="{repo_id}",\n'
    py += f'    repo_type="dataset",\n'
    py += f'    local_dir="{local_dir}",\n'
    py += f'    local_dir_use_symlinks=False,\n'
    py += f'    resume_download=True,\n'
    py += f'    max_workers=16\n'
    py += f'  )\n'
    py += f'  w("[DONE] {name} "+str(r))\n'
    py += 'except Exception as ex:\n'
    py += f'  w("[ERROR] {name} "+str(ex))\n'
    return py

def launch(repo, ldir, name):
    enc = base64.b64encode(make_py_fixed(repo, ldir, name).encode()).decode()
    r(f"mkdir -p '{LOGDIR}' '{ldir}'")
    r(f"echo '{enc}'|base64 -d>{LOGDIR}/dl_{name}.py&&chmod+{LOGDIR}/dl_{name}.py")
    r(f">{LOGDIR}/hf_{name}.log")
    r(f"nohup /usr/bin/python3 {LOGDIR}/dl_{name}.py>>{LOGDIR}/hf_{name}.log 2>&1&")

print("=" * 60)
print("🔧 修复版 — 补齐21个空白数据集")
print("=" * 60)

datasets = [
    ("dbdm44/fma_large",           f"{BASE}/a_music/fma_large",      "fma_large"),
    ("MathieuHerb/jamendo_audio",   f"{BASE}/a_music/jamendo_audio",  "jamendo"),
    ("sashavol/musicnet",           f"{BASE}/a_music/musicnet",        "musicnet"),
    ("myshell-ai/OpenMusic",        f"{BASE}/a_music/openmusic",       "openmusic"),
    ("Riamel/nanoMusic",            f"{BASE}/a_music/nanomusic",        "nanomusic"),
    ("merve/audioset_sl",           f"{BASE}/a_music/audioset_sl",     "audioset_sl"),
    ("bigcode/starcoderdata-python",       f"{BASE}/c_code/sc_python",        "sc_python"),
    ("SkyPilot/codealpaca_v1",             f"{BASE}/c_code/codealpaca_v1",    "codealpaca_v1"),
    ("bigcoding/leetcode-contests",        f"{BASE}/c_code/leetcode_contests","leetcode_contests"),
    ("THUDM/CodeGeeX-QA",                  f"{BASE}/c_code/codegeex_qa",      "codegeex_qa"),
    ("isek-ai/dracula_code",               f"{BASE}/c_code/dracula_code",     "dracula_code"),
    ("facebook/mms_asr",                   f"{BASE}/d_dialects/mms_asr",      "mms_asr"),
    ("facebook/mms_tts",                   f"{BASE}/d_dialects/mms_tts",      "mms_tts"),
    ("mozilla-foundation/common_voice_17_0",f"{BASE}/d_dialects/commonvoice17","commonvoice17"),
    ("majianl/wenetspeech_sensvoc_ime",    f"{BASE}/d_dialects/wenetspeech",  "wenetspeech"),
    ("KETI-Audio/korean-speech",            f"{BASE}/d_dialects/keti_korean",  "keti_korean"),
    ("MOJIMO/Singlish_ASR",                f"{BASE}/d_dialects/singlish_asr", "singlish_asr"),
    ("hfl/chinese_speech",                 f"{BASE}/d_dialects/cn_speech_v2", "cn_speech_v2"),
    ("keithito/ljspeech_ljspeech",          f"{BASE}/a2_tts_parallel/ljspeech_hf","ljspeech_hf"),
    ("Matthijs/musan-train",                f"{BASE}/a2_tts_parallel/musan_train","musan_train"),
    ("csukuangfj/vctk-audio-zero-speaker",  f"{BASE}/a2_tts_parallel/vctk_zero", "vctk_zero"),
]

for idx, (repo, ldir, name) in enumerate(datasets):
    launch(repo, ldir, name)
    if (idx+1) % 5 == 0:
        print(f"  启动 {idx+1}/{len(datasets)}...")

print(f"\n✅ 全部启动: {len(datasets)} 个")

# 验证语法: 测试一个
test_enc = base64.b64encode(make_py_fixed("test/repo", "/tmp/test", "syntax_check").encode()).decode()
r(f"echo '{test_enc}'|base64 -d>/tmp/syntax_test.py && /usr/bin/python3 -m py_compile /tmp/syntax_test.py 2>&1 && echo SYNTAX_OK || echo SYNTAX_FAIL")

# 等待并检查
time.sleep(10)
procs = r("ps aux | grep 'dl_' | grep python3 | grep -v grep | wc -l")
print(f"\n🔄 活跃进程: {procs}")

detail = r("ps aux | grep 'dl_' | grep python3 | grep -v grep")
if detail:
    print("\n进程列表:")
    for line in detail.split('\n'):
        p = line.split()
        if len(p) >= 11:
            n = p[11].split('/')[-1].replace('dl_','').replace('.py','')
            is_new = "🆕" if n not in ["fineweb","fineweb_edu","c4_clean","pile_dedup","pile_uncopyrighted","fleurs_v2"] else "🔄"
            print(f"  {is_new} PID={p[1]} CPU={p[2]}% → {n}")

disk = r("df -h NAS_VOLUME/ | tail -1")
print(f"\n💾 {disk}")

ssh.close()
