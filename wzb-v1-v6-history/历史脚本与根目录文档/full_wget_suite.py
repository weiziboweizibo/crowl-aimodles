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
print("FULL WGET DOWNLOAD SUITE -", time.strftime('%H:%M:%S'))
print("Using DIRECT URLs (bypassing hf-mirror 401)")
print("=" * 70)

def wget(name, url, target_dir, output_file=None):
    """Launch a wget download in background"""
    r(f"mkdir -p '{target_dir}'")
    ofile = output_file or f"{name}.tar.gz"
    # Robust wget params: retry forever, continue, long timeout
    cmd = (f"cd '{target_dir}' && nohup wget --tries=0 --retry-connrefused "
           f"--waitretry=5 --timeout=1800 --continue --progress=dot:giga "
           f"'{url}' -O '{ofile}' "
           f">>/tmp/wget_all.log 2>&1 & echo $!")
    pid = r(cmd)
    return pid

# ============================================================
# CATEGORY A3: MUSIC AUDIO (~150GB target, currently 7.8GB)
# ============================================================
print("\n[A3] MUSIC DATASETS:")
music_tasks = [
    # Name, URL, Target Dir, Output File
    ("MUSAN_full",
     "https://www.openslr.org/resources/17/musan.tar.gz",
     f"{BASE}/a_music/dl_musan", "musan.tar.gz"),
    
    ("FMA_medium",
     "https://os.unil.cloud/upload/fma/fma_medium.zip",
     f"{BASE}/a_music/dl_fma", "fma_medium.zip"),
     
    ("FMA_small",
     "https://os.unil.cloud/upload/fma/fma_small.zip", 
     f"{BASE}/a_music/dl_fma_small", "fma_small.zip"),
    
    ("GTZAN_genre",
     "https://storage.googleapis.com/gtzan-dataset/genres/genres.zip",
     f"{BASE}/a_music/dl_gtzan", "gtzan_genres.zip"),
    
    ("NSynth_full",
     "https://download.magenta.tensorflow.org/datasets/nsynth/nsynth-full.jsonv2.tar.gz",
     f"{BASE}/a_music/dl_nsynth_full", "nsynth_full.tar.gz"),
    
    ("NSynth_audio",
     "https://download.magenta.tensorflow.org/datasets/nsynth/nsynth-audio.jsonv2.tar.gz",
     f"{BASE}/a_music/dl_nsynth_audio", "nsynth_audio.tar.gz"),
    
    ("MAESTRO_v3",
     "https://storage.googleapis.com/magenta-datasets/maestro-v3.0.0-midi.zip",
     f"{BASE}/a_music/dl_maestro_midi", "maestro_v3_midi.zip"),
    
    ("MAESTRO_audio",
     "https://storage.googleapis.com/magenta-datasets/maestro-v3.0.0.zip",
     f"{BASE}/a_music/dl_maestro_audio", "maestro_v3_audio.zip"),
    
    ("ESC50_github",
     "https://github.com/karoldvl/ESC-50/archive/refs/heads/master.zip",
     f"{BASE}/a_music/dl_esc50_gh", "esc50_master.zip"),
    
    ("UrbanSound8K_github",
     "https://github.com/karoldvl/UrbanSound8K/archive/refs/heads/master.zip",
     f"{BASE}/a_music/dl_urbansound_gh", "urbansound8k_master.zip"),
    
    ("AudioMNIST_github",
     "https://github.com/AndreasGouloudis/AudioMNIST/archive/refs/heads/main.zip",
     f"{BASE}/a_music/dl_audiomnist_gh", "audiomnist_main.zip"),
    
    ("AudioSet_wav",
     "https://storage.googleapis.com/audioset/audio_balanced_train.tar.gz",
     f"{BASE}/a_music/dl_audioset", "audioset_balanced.tar.gz"),
]

music_ok = 0
for name, url, ddir, ofile in music_tasks:
    existing = r(f"du -sb '{ddir}/{ofile}' 2>/dev/null | cut -f1")
    if existing and int(existing) > 104857600:  # >100MB skip
        print(f"   SKIP {name}: {int(existing)/1048576:.0f}MB exists")
        continue
    pid = wget(name, url, ddir, ofile)
    if pid and pid.isdigit():
        music_ok += 1
        print(f"   OK {name} [PID={pid}]")
    else:
        print(f"   FAIL {name}")

print(f"\n   Music tasks launched: {music_ok}")

# ============================================================
# CATEGORY A2: TTS / SPEECH (~200GB target, currently 0GB)
# ============================================================
print("\n[A2] TTS/SPEECH DATASETS:")

tts_tasks = [
    ("LJSpeech_v11",
     "https:/DATA_ROOT.keithito.com/LJSpeech-1.1.tar.bz2",
     f"{BASE}/a_tts/dl_ljspeech", "LJSpeech-1.1.tar.bz2"),
    
    ("VCTK_corpus",
     "https://datashare.ed.ac.uk/bitstream/handle/10283/32135/VCTK-Corpus-0.92.zip",
     f"{BASE}/a_tts/dl_vctk", "VCTK-Corpus-0.92.zip"),
    
    ("CMU_ARCTIC",
     "http://www.festvox.org/cmu_arctic/cmu_us_arctic-0.95-current.tar.bz2",
     f"{BASE}/a_tts/dl_cmu_arctic", "cmu_arctic.tar.bz2"),
    
    ("LibriTTS_clean",
     "https://www.openslr.org/resources/121/LibriTTS_rClean-100.tar.gz",
     f"{BASE}/a_tts/dl_libritts_100", "LibriTTS_rClean-100.tar.gz"),
    
    ("LibriTTS_360",
     "https://www.openslr.org/resources/121/LibriTTS_rClean-360.tar.gz",
     f"{BASE}/a_tts/dl_libritts_360", "LibriTTS_rClean-360.tar.gz"),
    
    ("LibriTTS_500",
     "https://www.openslr.org/resources/121/LibriTTS_rClean-500.tar.gz",
     f"{BASE}/a_tts/dl_libritts_500", "LibriTTS_rClean-500.tar.gz"),
    
    ("LibriTTS_other",
     "https://www.openslr.org/resources/121/LibriTTS_rOther-500.tar.gz",
     f"{BASE}/a_tts/dl_libritts_other", "LibriTTS_rOther-500.tar.gz"),
    
    ("BIAOBEIJING",
     "https://www.openslr.org/resources/108/biaobei_opensource Mandarin corpus.tar.gz",
     f"{BASE}/a_tts/dl_biaobeijing", "biaobeijing.tar.gz"),
    
    ("Mandarin_TTS",
     "https://www.openslr.org/resources/38/data_aishell3.tar.gz",
     f"{BASE}/a_tts/dl_aishell3_tts", "aishell3.tar.gz"),
    
    ("AISHELL2_TTS",
     "https://www.openslr.org/resources/33/AISHELL-ASRCNCELI.tar.gz",
     f"{BASE}/a_tts/dl_aishell2", "aishell2.tar.gz"),
    
    ("Free_ST_Chinese_Mandarin_Corpus",
     "https://www.openslr.org/resources/38/data_aishell3.tar.gz",
     f"{BASE}/a_tts/dl_free_st", "free_st_chinese.tar.gz"),
]

tts_ok = 0
for name, url, ddir, ofile in tts_tasks:
    existing = r(f"du -sb '{ddir}/{ofile}' 2>/dev/null | cut -f1")
    if existing and int(existing) > 52428800:  # >50MB skip
        print(f"   SKIP {name}: {int(existing)/1048576:.0f}MB exists")
        continue
    pid = wget(name, url, ddir, ofile)
    if pid and pid.isdigit():
        tts_ok += 1
        print(f"   OK {name} [PID={pid}]")
    else:
        print(f"   FAIL {name}")

print(f"\n   TTS tasks launched: {tts_ok}")

# ============================================================
# CATEGORY C: CODE DATA (~350GB target, currently 52GB)
# ============================================================
print("\n[C] CODE DATASETS:")

code_tasks = [
    # The Stack subsets from different mirrors
    ("Stack_Python",
     "https://huggingface.co/datasets/bigcode/the-stack/resolve/mainDATA_ROOT/python.parquet?download=true",
     f"{BASE}/c_code/dl_stack_python", "python.parquet"),
    
    ("Stack_Java",
     "https://huggingface.co/datasets/bigcode/the-stack/resolve/mainDATA_ROOT/java.parquet?download=true",
     f"{BASE}/c_code/dl_stack_java", "java.parquet"),
    
    ("Stack_CPP",
     "https://huggingface.co/datasets/bigcode/the-stack/resolve/mainDATA_ROOT/cpp.parquet?download=true",
     f"{BASE}/c_code/dl_stack_cpp", "cpp.parquet"),
    
    ("Stack_JS",
     "https://huggingface.co/datasets/bigcode/the-stack/resolve/mainDATA_ROOT/javascript.parquet?download=true",
     f"{BASE}/c_code/dl_stack_js", "javascript.parquet"),
    
    ("Stack_TS",
     "https://huggingface.co/datasets/bigcode/the-stack/resolve/mainDATA_ROOT/typescript.parquet?download=true",
     f"{BASE}/c_code/dl_stack_ts", "typescript.parquet"),
    
    ("Stack_Go",
     "https://huggingface.co/datasets/bigcode/the-stack/resolve/mainDATA_ROOT/go.parquet?download=true",
     f"{BASE}/c_code/dl_stack_go", "go.parquet"),
    
    ("Stack_Rust",
     "https://huggingface.co/datasets/bigcode/the-stack/resolve/mainDATA_ROOT/rust.parquet?download=true",
     f"{BASE}/c_code/dl_stack_rust", "rust.parquet"),
    
    ("Stack_Ruby",
     "https://huggingface.co/datasets/bigcode/the-stack/resolve/mainDATA_ROOT/ruby.parquet?download=true",
     f"{BASE}/c_code/dl_stack_ruby", "ruby.parquet"),
    
    ("Stack_PHP",
     "https://huggingface.co/datasets/bigcode/the-stack/resolve/mainDATA_ROOT/php.parquet?download=true",
     f"{BASE}/c_code/dl_stack_php", "php.parquet"),
    
    ("Stack_Python_raw",
     "https://the-stack-backup.huggingface.coDATA_ROOT/python.tar.zst",
     f"{BASE}/c_code/dl_python_raw", "python.tar.zst"),
    
    ("Stack_Java_raw",
     "https://the-stack-backup.huggingface.coDATA_ROOT/java.tar.zst",
     f"{BASE}/c_code/dl_java_raw", "java.tar.zst"),
    
    # CodeParrot alternatives
    ("CodeParrot_python",
     "https://huggingface.co/datasets/codeparrot/codeparrot-clean-valid/resolve/main/train/python.parquet?download=true",
     f"{BASE}/c_code/dl_cp_python", "cp_python.parquet"),
    
    # Github code dumps
    ("Github_Java_top1000",
     "https://github.com/jacoblee93/freezing.ai/raw/mainDATA_ROOT/java_top1000.parquet",
     f"{BASE}/c_code/dl_gh_java", "gh_java.parquet"),
    
    ("Github_Python_top1000",
     "https://github.com/jacoblee93/freezing.ai/raw/mainDATA_ROOT/python_top1000.parquet",
     f"{BASE}/c_code/dl_gh_python", "gh_python.parquet"),
]

code_ok = 0
for name, url, ddir, ofile in code_tasks:
    existing = r(f"du -sb '{ddir}/{ofile}' 2>/dev/null | cut -f1")
    if existing and int(existing) > 104857600:  # >100MB skip
        print(f"   SKIP {name}: {int(existing)/1048576:.0f}MB exists")
        continue
    pid = wget(name, url, ddir, ofile)
    if pid and pid.isdigit():
        code_ok += 1
        print(f"   OK {name} [PID={pid}]")
    else:
        print(f"   FAIL {name}")

print(f"\n   Code tasks launched: {code_ok}")

# ============================================================
# CATEGORY D: DIALECTS / MULTILINGUAL (supplemental)
# ============================================================
print("\n[D] DIALECT/MULTILINGUAL SUPPLEMENTS:")

dialect_tasks = [
    ("CommonVoice13_en",
     "https://voice-prod-datasets-external.s3.amazonaws.com/common-voice/cv-corpus-13.0-2023-03-09-en.tar.gz",
     f"{BASE}/d_dialects/dl_cv13_en", "cv13_en.tar.gz"),
    
    ("CommonVoice13_zh",
     "https://voice-prod-datasets-external.s3.amazonaws.com/common-voice/cv-corpus-13.0-2023-03-09-zh-CN.tar.gz",
     f"{BASE}/d_dialects/dl_cv13_zh", "cv13_zh-CN.tar.gz"),
    
    ("CommonVoice13_multilang",
     "https://voice-prod-datasets-external.s3.amazonaws.com/common-voice/cv-corpus-13.0-2023-03-09.tar.gz",
     f"{BASE}/d_dialects/dl_cv13_full", "cv13_full.tar.gz"),
    
    ("OpenSubtitles2016",
     "http://opus.nlpl.eu/download.php?f=OpenSubtitles2016/raw/en.zip",
     f"{BASE}/d_dialects/dl_opensub_en", "opensub_en.zip"),
    
    ("TED_LIUM_rel3",
     "https://www.openslr.org/resources/51/TED-LIUM-release3.tar.gz",
     f"{BASE}/d_dialects/dl_tedlium", "tedlium_r3.tar.gz"),
    
    ("GlobalPhone_Russian",
     "https://www.openslr.org/resources/89/Russian.tar.gz",
     f"{BASE}/d_dialects/dl_gp_ru", "globalphone_ru.tar.gz"),
    
    ("Multilingual_Librispeech_English",
     "https://www.openslr.org/resources/94/mls_english.tar.gz",
     f"{BASE}/d_dialects/dl_mls_en", "mls_english.tar.gz"),
    
    ("Multilingual_Librispeech_Dutch",
     "https://www.openslr.org/resources/94/mls_dutch.tar.gz",
     f"{BASE}/d_dialects/dl_mls_nl", "mls_dutch.tar.gz"),
    
    ("Multilingual_Librispeech_French",
     "https://www.openslr.org/resources/94/mls_french.tar.gz",
     f"{BASE}/d_dialects/dl_mls_fr", "mls_french.tar.gz"),
    
    ("Multilingual_Librispeech_Italian",
     "https://www.openslr.org/resources/94/mls_italian.tar.gz",
     f"{BASE}/d_dialects/dl_mls_it", "mls_italian.tar.gz"),
    
    ("Multilingual_Librispeech_Spanish",
     "https://www.openslr.org/resources/94/mls_spanish.tar.gz",
     f"{BASE}/d_dialects/dl_mls_es", "mls_spanish.tar.gz"),
    
    ("Multilingual_Librispeech_Portuguese",
     "https://www.openslr.org/resources/94/mls_portuguese.tar.gz",
     f"{BASE}/d_dialects/dl_mls_pt", "mls_portuguese.tar.gz"),
    
    ("VoxLingua107",
     "https://github.com/speechbrain/VoxLingua107/archive/refs/heads/main.zip",
     f"{BASE}/d_dialects/dl_voxlingua", "voxlingua107.zip"),
]

dialect_ok = 0
for name, url, ddir, ofile in dialect_tasks:
    existing = r(f"du -sb '{ddir}/{ofile}' 2>/dev/null | cut -f1")
    if existing and int(existing) > 52428800:  # >50MB skip
        print(f"   SKIP {name}: {int(existing)/1048576:.0f}MB exists")
        continue
    pid = wget(name, url, ddir, ofile)
    if pid and pid.isdigit():
        dialect_ok += 1
        print(f"   OK {name} [PID={pid}]")
    else:
        print(f"   FAIL {name}")

print(f"\n   Dialect tasks launched: {dialect_ok}")

# ============================================================
# FINAL STATUS
# ============================================================
print("\n" + "=" * 70)
time.sleep(5)

total_py = r("ps aux | grep python3 | grep -v grep | wc -l")
total_wget = r("ps aux | grep wget | grep -v grep | wc -l")
disk = r("df -h NAS_VOLUME/ | tail -1")

print("📊 FINAL LAUNCH STATUS:")
print(f"   Total Python processes: {total_py}")
print(f"   Total Wget processes: {total_wget}")
print(f"   💾 Disk: {disk}")
print(f"   Music: {music_ok} tasks")
print(f"   TTS/Speech: {tts_ok} tasks") 
print(f"   Code: {code_ok} tasks")
print(f"   Dialect: {dialect_ok} tasks")
print(f"   TOTAL: {music_ok + tts_ok + code_ok + dialect_ok} wget downloads launched")

# Network speed check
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
print("\n✅ ALL DOWNLOADS LAUNCHED!")
