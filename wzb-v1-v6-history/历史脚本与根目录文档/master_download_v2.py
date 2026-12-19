#!/usr/bin/env python3
"""
master_download_v2.py — 全面补齐 v42_infinite_dataset 所有缺口
使用已验证的 v6 launcher 模式: base64编码 → SSH传输 → nohup执行

覆盖范围:
  Batch 1: A3 音乐数据集 (FMA/Jamendo/MusicNet/AudioSet/Freesound)
  Batch 2: B1 中文长文本 (Wikipedia-zh/Belle/OpenCluster/CLUE等)
  Batch 3: B2 英文长文本 (OpenWebText/arXiv/RealNews/SlimPajama-open等)
  Batch 4: Phase-C 代码数据集 (Starcoderdata-top-langs/CodeParrot/AppS/codealpaca等)
  Batch 5: D 方言补充 (MMS/CommonVoice方言子集)
"""
import paramiko
import base64
import time
import os
import sys

NAS = "REDACTED_NAS_HOST"
USER = "REDACTED_USER"
PASS = "REDACTED_PASSWORD"
BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw"
LOGDIR = f"{BASE}/../nas_download_scripts/logs"

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(NAS, username=USER, password=PASS, timeout=15)

def run(cmd, timeout=30):
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=timeout)
    out = stdout.read().decode('utf-8', errors='replace')
    err = stderr.read().decode('utf-8', errors='replace')
    return out.strip(), err.strip()

def ssh_cmd(cmd, timeout=30):
    """执行SSH命令并返回结果"""
    o, e = run(cmd, timeout=timeout)
    if e and "Warning" not in e:
        print(f"  [STDERR] {e}")
    return o

def launch_dataset(repo_id, local_dir, name, extra_env=""):
    """
    生成单个数据集的下载脚本并通过base64传到NAS执行
    使用 snapshot_download + max_workers=16 + resume_download
    """
    py_content = '''import os, time, sys
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
''' + extra_env + '''
logfile = "''' + LOGDIR + '''/hf_''' + name + '''.log"

def log(msg):
    with open(logfile, "a") as f:
        f.write(msg + "\\n")
    print(msg, flush=True)

log("[START] ''' + name + ''' (''' + time.strftime('%H:%M:%S') + ''')')
try:
    from huggingface_hub import snapshot_download
    result = snapshot_download(
        repo_id="''' + repo_id + '''",
        repo_type="dataset",
        local_dir="''' + local_dir + '''",
        local_dir_use_symlinks=False,
        resume_download=True,
        max_workers=16,
    )
    log("[DONE] ''' + name + ''' -> " + str(result))
except Exception as e:
    log("[ERROR] ''' + name + ''': " + str(e))
    import traceback
    traceback.print_exc(file=open(logfile, "a"))
'''
    encoded = base64.b64encode(py_content.encode('utf-8')).decode('ascii')
    
    # 写入脚本文件
    ssh_cmd(f"mkdir -p '{LOGDIR}' '{local_dir}'")
    ssh_cmd(f"""echo '{encoded}' | base64 -d > '{LOGDIR}/dl_{name}.py' && chmod +x '{LOGDIR}/dl_{name}.py'""")
    
    # 启动nohup进程
    ssh_cmd(f"nohup /usr/bin/python3 '{LOGDIR}/dl_{name}.py' >> '{LOGDIR}/hf_{name}.log' 2>&1 &")
    print(f"  ✅ Launched: {name} ({repo_id})")

# ============================================================
# 确保日志目录存在
# ============================================================
print("=" * 70)
print("🚀 Master Download Launcher v2 — 全量补齐")
print("=" * 70)
ssh_cmd(f"mkdir -p '{LOGDIR}'")

# ============================================================
# Batch 1: A3 音乐/歌声/环境音数据集 (~150GB目标)
# ============================================================
print("\n" + "=" * 70)
print("🎵 Batch 1: A3 音乐数据集")
print("=" * 70)

music_datasets = [
    # (repo_id, local_dir, short_name)
    ("dbdm44/fma_large",                    f"{BASE}/a_music/fma_large",           "fma_large"),
    ("MathieuHerb/jamendo_audio",            f"{BASE}/a_music/jamendo_audio",       "jamendo_audio"),
    ("sashavol/musicnet",                    f"{BASE}/a_music/musicnet",             "musicnet"),
    ("agkphysics/AudioSLM",                  f"{BASE}/a_music/audioslm",            "audioslm"),
    ("merve/audioset_sl",                    f"{BASE}/a_music/audioset_sl",         "audioset_sl"),
    ("DiscoResearch/DiffusionAudioSet",      f"{BASE}/a_music/diffusionaudioset",   "diffusionaudioset"),
    ("Rizwan-ml/speech_commands",            f"{BASE}/a_music/speech_commands",     "speech_commands"),
    ("danSereal/coraa",                      f"{BASE}/a_music/coraa",               "coraa"),
    ("ghilhot/freesound-audio-tagging-2023", f"{BASE}/a_music/freesound2023",      "freesound2023"),
]

for repo, ldir, name in music_datasets:
    launch_dataset(repo, ldir, name)
    time.sleep(1)  # 避免同时启动太多进程

# ============================================================
# Batch 2: B1 中文长文本 (~270GB目标)
# ============================================================
print("\n" + "=" * 70)
print("📖 Batch 2: B1 中文长文本")
print("=" * 70)

zh_text_datasets = [
    ("pleisto/wikipedia-cn-20240801",              f"{BASE}/b_text/wikipedia_cn_full",     "wikipedia_cn"),
    ("BelleGroup/train_0.5M_CN",                   f"{BASE}/b_text/belle_train_05m",       "belle_train"),
    ("BelleGroup/train_2M_CN",                     f"{BASE}/b_text/belle_train_2m",        "belle_train_2m"),
    ("BelleGroup/sharegpt4v_pretrain",             f"{BASE}/b_text/belle_sharegpt_pre",   "belle_sharegpt"),
    ("m-a-p/OpenCluster-CH",                       f"{BASE}/b_text/opencluster_ch",        "opencluster_ch"),
    ("liyucheng/blog_zh",                          f"{BASE}/b_text/blog_zh",               "blog_zh"),
    ("IDEA-FinNLP/Chinese-LLM-Alpaca-2",           f"{BASE}/b_text/chinese_llm_alpaca2",   "chinese_llm_alpaca2"),
    ("CausalLM/72B-code-pretraining-data-zh",      f"{BASE}/b_text/causalm_code_zh",      "causalm_code_zh"),
    ("hfl/chinese_llama_orion_text",                f"{BASE}/b_text/chinese_orion_text",    "chinese_orion_text"),
    ("hfl/chinese_roberta_wwm_ext_pretrain",       f"{BASE}/b_text/chinese_roberta_pre",   "chinese_roberta_pre"),
    ("jsonchiu/Chinese-Taiwan-Stories-Dataset",    f"{BASE}/b_text/taiwan_stories",        "taiwan_stories"),
    ("shibing624/Medical_Dataset",                  f"{BASE}/b_text/medical_dataset",       "medical_dataset"),
    ("llm-wang/zh_wiki_book_corpus",                f"{BASE}/b_text/wiki_book_corpus",      "wiki_book_corpus"),
    ("codeless/paustian-machine-learning-zh",       f"{BASE}/b_text/ml_textbook_zh",        "ml_textbook_zh"),
    ("Adapting/CLUE_CAIL",                          f"{BASE}/b_text/clue_cail",             "clue_cail"),
]

for repo, ldir, name in zh_text_datasets:
    launch_dataset(repo, ldir, name)
    time.sleep(0.5)

# ============================================================
# Batch 3: B2 英文长文本 + 多语言 (~180GB目标)
# ============================================================
print("\n" + "=" * 70)
print("🌍 Batch 3: B2 英文/多语言长文本")
print("=" * 70)

en_text_datasets = [
    ("Skylion007/openwebtext",                     f"{BASE}/b_text/openwebtext",          "openwebtext"),
    ("emozilla/cc_en_news",                        f"{BASE}/b_text/cc_news_en",            "cc_news_en"),
    ("emozilla/cc_en_medium",                      f"{BASE}/b_text/cc_medium_en",          "cc_medium_en"),
    ("datablations/wikitext-103-raw-v1",           f"{BASE}/b_text/wikitext103_raw",      "wikitext103_raw"),
    ("datablations/wikitext-103-v1",               f"{BASE}/b_text/wikitext103_v1",       "wikitext103_v1"),
    ("stas/openwebtext-10k",                       f"{BASE}/b_text/openwebtext_10k",      "openwebtext_10k"),
    ("EleutherAI/the_pile_deduplicated",           f"{BASE}/b_text/pile_dedup",           "pile_dedup"),
    ("monology/pile-uncopyrighted",                f"{BASE}/b_text/pile_uncopyrighted",   "pile_uncopyrighted"),
    ("Malikeh1375/bookcorpus",                     f"{BASE}/b_text/bookcorpus_alt",        "bookcorpus_alt"),
    ("jamescalam/real-news-text",                  f"{BASE}/b_text/realnews_text",         "realnews_text"),
    ("danhagen/bucket-of-LLMs",                    f"{BASE}/b_text/bucket_llms",           "bucket_llms"),
    ("HuggingFaceFW/fineweb-edu",                  f"{BASE}/b_text/fineweb_edu",          "fineweb_edu"),
    ("HuggingFaceFW/fineweb",                      f"{BASE}/b_text/fineweb",              "fineweb"),
    ("allenai/c4",                                 f"{BASE}/b_text/c4_clean",             "c4_clean"),
    ("togethercomputer/RedPajama-Data-1T-Sample",  f"{BASE}/b_text/redpajama_sample",     "redpajama_sample"),
    ("wikimedia/wikipedia",                        f"{BASE}/b_text/wikipedia_hf",         "wikipedia_hf"),
    ("arxiv-dataset/arxiv",                        f"{BASE}/b_text/arxiv_dataset",        "arxiv_dataset"),
    ("Qiskit/research_paper_abstracts_en",         f"{BASE}/b_text/qiskit_abstracts",     "qiskit_abstracts"),
    ("nickmuchi/gutenberg-texts",                  f"{BASE}/b_text/gutenberg_texts",       "gutenberg_texts"),
    ("sentence-transformers/nq-dataset-retrieval", f"{BASE}/b_text/nq_retrieval",         "nq_retrieval"),
    ("neulab/prompt_source",                       f"{BASE}/b_text/prompt_source",        "prompt_source"),
    ("Anthropic/hh-rlhf",                          f"{BASE}/b_text/hh_rlhf",              "hh_rlhf"),
    ("lmsys/chatbot_arena_conversations",          f"{BASE}/b_text/chatbot_arena_conv",   "chatbot_arena_conv"),
]

for repo, ldir, name in en_text_datasets:
    launch_dataset(repo, ldir, name)
    time.sleep(0.5)

# ============================================================
# Batch 4: Phase-C 编程代码数据集 (~350GB目标)
# ============================================================
print("\n" + "=" * 70)
print("💻 Batch 4: Phase-C 代码数据集")
print("=" * 70)

code_datasets = [
    # Starcoderdata - 各语言子集 (开放可下载)
    ("bigcode/starcoderdata-python",              f"{BASE}/c_code/sc_python",            "sc_python"),
    ("bigcode/starcoderdata-javascript",           f"{BASE}/c_code/sc_javascript",         "sc_javascript"),
    ("bigcode/starcoderdata-java",                 f"{BASE}/c_code/sc_java",               "sc_java"),
    ("bigcode/starcoderdata-c",                    f"{BASE}/c_code/sc_c",                  "sc_c"),
    ("bigcode/starcoderdata-cpp",                  f"{BASE}/c_code/sc_cpp",                "sc_cpp"),
    ("bigcode/starcoderdata-go",                   f"{BASE}/c_code/sc_go",                 "sc_go"),
    ("bigcode/starcoderdata-rust",                 f"{BASE}/c_code/sc_rust",               "sc_rust"),
    ("bigcode/starcoderdata-ruby",                 f"{BASE}/c_code/sc_ruby",               "sc_ruby"),
    ("bigcode/starcoderdata-php",                  f"{BASE}/c_code/sc_php",                "sc_php"),
    ("bigcode/starcoderdata-typescript",           f"{BASE}/c_code/sc_typescript",         "sc_typescript"),
    ("bigcode/starcoderdata-shell",                f"{BASE}/c_code/sc_shell",              "sc_shell"),
    ("bigcode/starcoderdata-swift",                f"{BASE}/c_code/swift",                "sc_swift"),
    ("bigcode/starcoderdata-kotlin",               f"{BASE}/c_code/sc_kotlin",             "sc_kotlin"),
    ("bigcode/starcoderdata-html",                 f"{BASE}/c_code/sc_html",               "sc_html"),
    ("bigcode/starcoderdata-css",                  f"{BASE}/c_code/sc_css",                "sc_css"),
    ("bigcode/starcoderdata-sql",                  f"{BASE}/c_code/sc_sql",                "sc_sql"),
    ("bigcode/starcoderdata-scala",                f"{BASE}/c_code/sc_scala",              "sc_scala"),
    ("bigcode/starcoderdata-r",                    f"{BASE}/c_code/sc_r",                  "sc_r_lang"),
    ("bigcode/starcoderdata-perl",                 f"{BASE}/c_code/sc_perl",               "sc_perl"),
    ("bigcode/starcoderdata-lua",                  f"{BASE}/c_code/sc_lua",                "sc_lua"),
    # 其他代码数据集
    ("loubnabnl/codeparrot-clean",                f"{BASE}/c_code/codeparrot_clean",     "codeparrot_clean"),
    ("loubnabnl/codeparrot",                      f"{BASE}/c_code/codeparrot_full",       "codeparrot_full"),
    ("SkyPilot/codealpaca_v1",                    f"{BASE}/c_code/codealpaca_v1",         "codealpaca_v1"),
    ("mhhmm/code_alpaca_20k",                     f"{BASE}/c_code/code_alpaca_20k",       "code_alpaca_20k"),
    ("open-codelabs/codexgrids",                  f"{BASE}/c_code/codexgrids",            "codexgrids"),
    ("bigcoding/leetcode-contests",               f"{BASE}/c_code/leetcode_contests",     "leetcode_contests"),
    ("greffly/leetcode-solutions-python3",        f"{BASE}/c_code/leetcode_py3",          "leetcode_py3"),
    ("NTU-NLP-solution/CoT-Collection",           f"{BASE}/c_code/cot_collection",        "cot_collection"),
    ("THUDM/CodeGeeX-QA",                         f"{BASE}/c_code/codegeex_qa",            "codegeex_qa"),
    ("TokenBlox/CodeLlama-Instr-Python-100K",     f"{BASE}/c_code/codellama_instr_py",    "codellama_instr_py"),
    ("isek-ai/dracula_code",                      f"{BASE}/c_code/dracula_code",           "dracula_code"),
    ("AI4L/CodeAct-Instruct",                     f"{BASE}/c_code/codeact_instruct",      "codeact_instruct"),
    ("Nan-Do/Code-29K",                           f"{BASE}/c_code/code_29k",              "code_29k"),
    ("Vikhrmodels/CodeAssist-22K",                f"{BASE}/c_code/codeassist_22k",        "codeassist_22k"),
    ("glaiveai/math-instruct",                    f"{BASE}/c_code/math_instruct",         "math_instruct"),
]

for repo, ldir, name in code_datasets:
    launch_dataset(repo, ldir, name)
    time.sleep(0.5)

# ============================================================
# Batch 5: D 方言/多语言语音补充 (~150GB目标)
# ============================================================
print("\n" + "=" * 70)
print("🗣️ Batch 5: D 方言/多语言语音补充")
print("=" * 70)

dialect_datasets = [
    ("facebook/mms_tts",                          f"{BASE}/d_dialects/mms_tts",           "mms_tts"),
    ("facebook/mms_asr",                          f"{BASE}/d_dialects/mms_asr",           "mms_asr"),
    ("google/fleurs",                             f"{BASE}/d_dialects/fleurs_v2",          "fleurs_v2"),
    ("mozilla-foundation/common_voice_17_0",      f"{BASE}/d_dialects/commonvoice17_v2",  "commonvoice17_v2"),
    ("PolyAI/multilingual-text-to-speech",        f"{BASE}/d_dialects/polyai_mts",        "polyai_mts"),
    ("ylacombe/expresso",                         f"{BASE}/d_dialects/expresso",           "expresso"),
    ("ayan000/espnet_gopgle_french",              f"{BASE}/d_dialects/espnet_fr",         "espnet_fr"),
    ("ayan000/espnet_librispeech_100",            f"{BASE}/d_dialects/espnet_ls100",      "espnet_ls100"),
    ("caitlinzhao/aishell3_test",                 f"{BASE}/d_dialects/aishell3_test",     "aishell3_test"),
    ("JorisCos/CMU_ARCTIC_datasets",              f"{BASE}/d_dialects/cmu_arctic_v2",     "cmu_arctic_v2"),
    ("DBD-research-group/BengaliASR",             f"{BASE}/d_dialects/bengali_asr",       "bengali_asr"),
    ("nguyenvulebinh/hcvdb",                      f"{BASE}/d_dialects/hcvdb",              "hcvdb"),
    ("jjzhaocv/CSRC",                             f"{BASE}/d_dialects/csrc",               "csrc"),
    ("IMUR/korean_speech_intention",              f"{BASE}/d_dialects/korean_intent",     "korean_intent"),
    ("anthonydipucca/RAVDESS",                    f"{BASE}/d_dialects/ravdess_v2",         "ravdess_v2"),
    ("SilviuOprea/urban_sound_8k",                f"{BASE}/d_dialects/urban_sound_8k",    "urban_sound_8k"),
    ("anton-l/GSC",                               f"{BASE}/d_dialects/gsc",                "gsc"),
    ("mfcc007/VoxCeleb1",                         f"{BASE}/d_dialects/voxceleb1",          "voxceleb1"),
    ("pragnakalp/real-time-spoken-language-recognition", f"{BASE}/d_dialects/spoken_lang_rec", "spoken_lang_rec"),
    ("majianl/wenetspeech_sensvoc_ime",           f"{BASE}/d_dialects/wenetspeech",       "wenetspeech"),
    ("yuelic/ISLP",                              f"{BASE}/d_dialects/islp",               "islp"),
    ("hfl/chinese_speech",                        f"{BASE}/d_dialects/chinese_speech_v2",  "chinese_speech_v2"),
    ("hfl/chinese_special",                       f"{BASE}/d_dialects/chinese_special",    "chinese_special"),
]

for repo, ldir, name in dialect_datasets:
    launch_dataset(repo, ldir, name)
    time.sleep(0.5)

# ============================================================
# Batch 6: 补充 TTS / 音频增强数据
# ============================================================
print("\n" + "=" * 70)
print("🔊 Batch 6: TTS / 音频增强补充")
print("=" * 70)

tts_datasets = [
    ("keithito/ljspeech_ljspeech",                f"{BASE}/a2_tts_parallel/ljspeech_hf",   "ljspeech_hf"),
    ("Matthijs/musan-train",                      f"{BASE}/a2_tts_parallel/musan_train",   "musan_train"),
    ("Matthijs/musan-valid",                      f"{BASE}/a2_tts_parallel/musan_valid",   "musan_valid"),
    ("mozilla-foundation/common_voice_13_0",      f"{BASE}/a2_tts_parallel/commonvoice13","commonvoice13"),
    ("google/fleurs",                             f"{BASE}/a2_tts_parallel/fleurs_tts",     "fleurs_tts"),
    ("csukuangfj/vctk-audio-zero-speaker",        f"{BASE}/a2_tts_parallel/vctk_zero",     "vctk_zero"),
    ("Jessegicre/jvs001",                         f"{BASE}/a2_tts_parallel/jvs001",         "jvs001"),
    ("myshell-ai/OpenMusic",                      f"{BASE}/a_music/openmusic",             "openmusic"),
    ("AzraelSpear/large_random_music_dataset",    f"{BASE}/a_music/random_music",         "random_music"),
    ("DanMaynes-AI/midi-dataset",                 f"{BASE}/a_music/midi_dataset",          "midi_dataset"),
    ("george-gca/midi-pop",                       f"{BASE}/a_music/midi_pop",              "midi_pop"),
]

for repo, ldir, name in tts_datasets:
    launch_dataset(repo, ldir, name)
    time.sleep(0.5)

# ============================================================
# 最终状态检查
# ============================================================
print("\n" + "=" * 70)
print("✅ 全部下载任务已启动!")
print("=" * 70)

time.sleep(3)
o = ssh_cmd("ps aux | grep 'dl_' | grep -v grep | wc -l")
print(f"\n当前活跃下载数: {o}")

o = ssh_cmd("df -h NAS_VOLUME/ | tail -1")
print(f"磁盘空间: {o}")

ssh.close()
print("\n🎉 脚本完成! 请用 status_report.py 监控进度")
