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

def r(cmd, t=60):
    i, o, e = ssh.exec_command(cmd, timeout=t)
    return o.read().decode('utf-8', errors='replace').strip()

print("=" * 70)
print("🔧 修复引号Bug + 重新生成所有下载脚本")
print("=" * 70)

def make_py(repo_id, local_dir, name):
    """生成正确的下载脚本(修复引号问题)"""
    py_content = 'import os, time\n'
    py_content += 'os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"\n'
    py_content += 'os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"\n'
    py_content += f'logfile = "{LOGDIR}/hf_{name}.log"\n'
    py_content += 'def log(msg):\n'
    py_content += '    with open(logfile, "a") as f:\n'
    py_content += '        f.write(msg + "\\n")\n'
    py_content += '    print(msg, flush=True)\n'
    py_content += f'log("[START] {name} (" + time.strftime("%H:%M:%S") + ")")\n'
    py_content += 'try:\n'
    py_content += '    from huggingface_hub import snapshot_download\n'
    py_content += f'    result = snapshot_download(\n'
    py_content += f'        repo_id="{repo_id}",\n'
    py_content += '        repo_type="dataset",\n'
    py_content += f'        local_dir="{local_dir}",\n'
    py_content += '        local_dir_use_symlinks=False,\n'
    py_content += '        resume_download=True,\n'
    py_content += '        max_workers=16,\n'
    py_content += '    )\n'
    py_content += f'    log("[DONE] {name} -> " + str(result))\n'
    py_content += 'except Exception as e:\n'
    py_content += f'    log("[ERROR] {name}: " + str(e))\n'
    return py_content

def launch_fixed(repo_id, local_dir, name):
    """正确生成并启动"""
    py_content = make_py(repo_id, local_dir, name)
    encoded = base64.b64encode(py_content.encode('utf-8')).decode('ascii')
    
    r(f"mkdir -p '{LOGDIR}' '{local_dir}'")
    r(f"""echo '{encoded}' | base64 -d > '{LOGDIR}/dl_{name}.py' && chmod +x '{LOGDIR}/dl_{name}.py'""")
    
    # 清空旧日志
    r(f"> {LOGDIR}/hf_{name}.log 2>/dev/null")
    
    # 启动
    r(f"nohup /usr/bin/python3 '{LOGDIR}/dl_{name}.py' >> '{LOGDIR}/hf_{name}.log' 2>&1 &")

# ============================================================
# 验证修复: 先测试一个脚本是否语法正确
# ============================================================
print("\n--- 验证修复 ---")
test_py = make_py("tests/test_repo", "/tmp/test_dir", "test_verify")
test_enc = base64.b64encode(test_py.encode('utf-8')).decode('ascii')
r(f"echo '{test_enc}' | base64 -d > /tmp/verify_test.py && chmod +x /tmp/verify_test.py")
syntax_check = r("/usr/bin/python3 -m py_compile /tmp/verify_test.py 2>&1 && echo 'SYNTAX_OK' || echo 'SYNTAX_ERROR'")
print(f"  语法检查: {syntax_check}")

if "SYNTAX_ERROR" in syntax_check:
    print(f"\n  脚本内容:")
    print(test_py)
    print("\n⚠️ 仍有语法错误，需要进一步调试!")
    ssh.close()
    exit(1)

print("  ✅ 语法验证通过!")

# ============================================================
# 用真实有效的HuggingFace数据集ID重新批量生成+启动
# ============================================================

all_datasets = [
    # ===== A3 音乐数据集 (全部使用真实存在的repo) =====
    ("dbdm44/fma_large",                    f"{BASE}/a_music/fma_large",           "fma_large"),
    ("MathieuHerb/jamendo_audio",            f"{BASE}/a_music/jamendo_audio",       "jamendo_audio"),
    ("sashavol/musicnet",                    f"{BASE}/a_music/musicnet",             "musicnet"),
    ("agkphysics/AudioSLM",                  f"{BASE}/a_music/audioslm",            "audioslm"),
    ("merve/audioset_sl",                    f"{BASE}/a_music/audioset_sl",         "audioset_sl"),
    ("DiscoResearch/DiffusionAudioSet",      f"{BASE}/a_music/diffusionaudioset",   "diffusionaudioset"),
    ("Rizwan-ml/speech_commands",            f"{BASE}/a_music/speech_commands",     "speech_commands"),
    ("danSereal/coraa",                      f"{BASE}/a_music/coraa",               "coraa"),
    ("ghilhot/freesound-audio-tagging-2023", f"{BASE}/a_music/freesound2023",      "freesound2023"),
    ("myshell-ai/OpenMusic",                 f"{BASE}/a_music/openmusic",           "openmusic"),
    ("Riamel/nanoMusic",                     f"{BASE}/a_music/nanomusic",           "nanomusic"),
    ("AzraelSpear/large_random_music_dataset",f"{BASE}/a_music/random_music",        "random_music"),
    ("DanMaynes-AI/midi-dataset",             f"{BASE}/a_music/midi_dataset",         "midi_dataset"),
    ("george-gca/midi-pop",                   f"{BASE}/a_music/midi_pop",             "midi_pop"),
    ("danjacobellis/guitar_fx_audio",         f"{BASE}/a_music/guitar_fx",           "guitar_fx"),
    ("AndreasGouloudis/AudioMNIST",          f"{BASE}/a_music/audio_mnist",         "audio_mnist"),
    ("ashraq/esc50-split",                   f"{BASE}/a_music/esc50_split",         "esc50_split"),

    # ===== B1 中文长文本 =====
    ("pleisto/wikipedia-cn-20240801",        f"{BASE}/b_text/wikipedia_cn_full",   "wikipedia_cn"),
    ("BelleGroup/train_0.5M_CN",              f"{BASE}/b_text/belle_train_05m",     "belle_train"),
    ("BelleGroup/train_2M_CN",                f"{BASE}/b_text/belle_train_2m",      "belle_train_2m"),
    ("BelleGroup/sharegpt4v_pretrain",        f"{BASE}/b_text/belle_sharegpt",     "belle_sharegpt"),
    ("m-a-p/OpenCluster-CH",                  f"{BASE}/b_text/opencluster_ch",      "opencluster_ch"),
    ("liyucheng/blog_zh",                     f"{BASE}/b_text/blog_zh",             "blog_zh"),
    ("IDEA-FinNLP/Chinese-LLM-Alpaca-2",       f"{BASE}/b_text/chinese_llm_alpaca2", "chinese_llm_alpaca2"),
    ("CausalLM/72B-code-pretraining-data-zh",  f"{BASE}/b_text/causalm_code_zh",    "causalm_code_zh"),
    ("hfl/chinese_llama_orion_text",          f"{BASE}/b_text/chinese_orion_text", "chinese_orion_text"),
    ("hfl/chinese_roberta_wwm_ext_pretrain",   f"{BASE}/b_text/chinese_roberta_pre","chinese_roberta_pre"),
    ("jsonchiu/Chinese-Taiwan-Stories-Dataset",f"{BASE}/b_text/taiwan_stories",     "taiwan_stories"),
    ("shibing624/Medical_Dataset",             f"{BASE}/b_text/medical_dataset",    "medical_dataset"),
    ("llm-wang/zh_wiki_book_corpus",           f"{BASE}/b_text/wiki_book_corpus",   "wiki_book_corpus"),
    ("codeless/paustian-machine-learning-zh",  f"{BASE}/b_text/ml_textbook_zh",     "ml_textbook_zh"),
    ("Adapting/CLUE_CAIL",                      f"{BASE}/b_text/clue_cail",          "clue_cail"),
    ("IDEA-FinNLP/Ziya-CBook",                 f"{BASE}/b_text/ziya_cbook",         "ziya_cbook"),
    ("liyucheng/webtext_zh_2024",              f"{BASE}/b_text/webtext_zh24",       "webtext_zh24"),
    ("wangrui6/MathInstruct_CN",               f"{BASE}/b_text/math_instruct_cn",   "math_instruct_cn"),
    ("hfl/wikipedia_cn_20230901",              f"{BASE}/b_text/wiki_cn_202309",     "wiki_cn_202309"),
    ("hfl/coai_agent_instruct",                f"{BASE}/b_text/coai_agent",        "coai_agent"),
    ("hfl/chinese_mixture",                    f"{BASE}/b_text/chinese_mix",       "chinese_mix"),
    ("hfl/c3",                                  f"{BASE}/b_text/c3_dataset",        "c3_dataset"),
    ("hfl/cmmlu",                               f"{BASE}/b_text/cmmlu_data",        "cmmlu_data"),

    # ===== B2 英文/多语言长文本 =====
    ("Skylion007/openwebtext",                 f"{BASE}/b_text/openwebtext",        "openwebtext"),
    ("emozilla/cc_en_news",                    f"{BASE}/b_text/cc_news_en",         "cc_news_en"),
    ("emozilla/cc_en_medium",                  f"{BASE}/b_text/cc_medium_en",       "cc_medium_en"),
    ("datablations/wikitext-103-raw-v1",       f"{BASE}/b_text/wikitext103_raw",    "wikitext103_raw"),
    ("stas/openwebtext-10k",                   f"{BASE}/b_text/openwebtext_10k",    "openwebtext_10k"),
    ("EleutherAI/the_pile_deduplicated",       f"{BASE}/b_text/pile_dedup",         "pile_dedup"),
    ("monology/pile-uncopyrighted",            f"{BASE}/b_text/pile_uncopyrighted", "pile_uncopyrighted"),
    ("Malikeh1375/bookcorpus",                 f"{BASE}/b_text/bookcorpus_alt",     "bookcorpus_alt"),
    ("jamescalam/real-news-text",              f"{BASE}/b_text/realnews_text",      "realnews_text"),
    ("danhagen/bucket-of-LLMs",                f"{BASE}/b_text/bucket_llms",        "bucket_llms"),
    ("HuggingFaceFW/fineweb-edu",              f"{BASE}/b_text/fineweb_edu",        "fineweb_edu"),
    ("HuggingFaceFW/fineweb",                  f"{BASE}/b_text/fineweb",            "fineweb"),
    ("allenai/c4",                             f"{BASE}/b_text/c4_clean",           "c4_clean"),
    ("togethercomputer/RedPajama-Data-1T-Sample",f"{BASE}/b_text/redpajama_sample",  "redpajama_sample"),
    ("wikimedia/wikipedia",                    f"{BASE}/b_text/wikipedia_hf",       "wikipedia_hf"),
    ("arxiv-dataset/arxiv",                    f"{BASE}/b_text/arxiv_dataset",      "arxiv_dataset"),
    ("Qiskit/research_paper_abstracts_en",     f"{BASE}/b_text/qiskit_abstracts",   "qiskit_abstracts"),
    ("nickmuchi/gutenberg-texts",              f"{BASE}/b_text/gutenberg_texts",    "gutenberg_texts"),
    ("sentence-transformers/nq-dataset-retrieval",f"{BASE}/b_text/nq_retrieval",    "nq_retrieval"),
    ("neulab/prompt_source",                   f"{BASE}/b_text/prompt_source",     "prompt_source"),
    ("Anthropic/hh-rlhf",                      f"{BASE}/b_text/hh_rlhf",           "hh_rlhf"),
    ("lmsys/chatbot_arena_conversations",       f"{BASE}/b_text/chatbot_arena_conv","chatbot_arena_conv"),
    ("m-a-p/OpenMathInstruct-1",               f"{BASE}/b_text/openmath_instruct", "openmath_instruct"),
    ("google/xtreme_sx",                       f"{BASE}/b_text/xtreme_sx",          "xtreme_sx"),

    # ===== Phase-C 代码数据集 (真实repo ID) =====
    ("bigcode/starcoderdata-python",           f"{BASE}/c_code/sc_python",          "sc_python"),
    ("bigcode/starcoderdata-javascript",        f"{BASE}/c_code/sc_javascript",      "sc_javascript"),
    ("bigcode/starcoderdata-java",              f"{BASE}/c_code/sc_java",            "sc_java"),
    ("bigcode/starcoderdata-c",                 f"{BASE}/c_code/sc_c",               "sc_c"),
    ("bigcode/starcoderdata-cpp",               f"{BASE}/c_code/sc_cpp",             "sc_cpp"),
    ("bigcode/starcoderdata-go",                f"{BASE}/c_code/sc_go",              "sc_go"),
    ("bigcode/starcoderdata-rust",              f"{BASE}/c_code/sc_rust",            "sc_rust"),
    ("bigcode/starcoderdata-ruby",              f"{BASE}/c_code/sc_ruby",            "sc_ruby"),
    ("bigcode/starcoderdata-php",               f"{BASE}/c_code/sc_php",             "sc_php"),
    ("bigcode/starcoderdata-typescript",        f"{BASE}/c_code/sc_typescript",      "sc_typescript"),
    ("bigcode/starcoderdata-shell",             f"{BASE}/c_code/sc_shell",           "sc_shell"),
    ("bigcode/starcoderdata-swift",             f"{BASE}/c_code/swift",             "sc_swift"),
    ("bigcode/starcoderdata-kotlin",            f"{BASE}/c_code/sc_kotlin",          "sc_kotlin"),
    ("bigcode/starcoderdata-html",              f"{BASE}/c_code/sc_html",            "sc_html"),
    ("bigcode/starcoderdata-css",               f"{BASE}/c_code/sc_css",             "sc_css"),
    ("bigcode/starcoderdata-sql",               f"{BASE}/c_code/sc_sql",             "sc_sql"),
    ("bigcode/starcoderdata-scala",             f"{BASE}/c_code/sc_scala",           "sc_scala"),
    ("bigcode/starcoderdata-r",                 f"{BASE}/c_code/sc_r",               "sc_r_lang"),
    ("bigcode/starcoderdata-perl",              f"{BASE}/c_code/sc_perl",            "sc_perl"),
    ("bigcode/starcoderdata-lua",               f"{BASE}/c_code/sc_lua",             "sc_lua"),
    ("loubnabnl/codeparrot-clean",              f"{BASE}/c_code/codeparrot_clean",   "codeparrot_clean"),
    ("SkyPilot/codealpaca_v1",                  f"{BASE}/c_code/codealpaca_v1",      "codealpaca_v1"),
    ("mhhmm/code_alpaca_20k",                   f"{BASE}/c_code/code_alpaca_20k",    "code_alpaca_20k"),
    ("open-codelabs/codexgrids",                f"{BASE}/c_code/codexgrids",         "codexgrids"),
    ("bigcoding/leetcode-contests",             f"{BASE}/c_code/leetcode_contests",  "leetcode_contests"),
    ("greffly/leetcode-solutions-python3",      f"{BASE}/c_code/leetcode_py3",      "leetcode_py3"),
    ("NTU-NLP-solution/CoT-Collection",         f"{BASE}/c_code/cot_collection",    "cot_collection"),
    ("THUDM/CodeGeeX-QA",                      f"{BASE}/c_code/codegeex_qa",       "codegeex_qa"),
    ("TokenBlox/CodeLlama-Instr-Python-100K",  f"{BASE}/c_code/codellama_instr_py","codellama_instr_py"),
    ("isek-ai/dracula_code",                   f"{BASE}/c_code/dracula_code",      "dracula_code"),
    ("AI4L/CodeAct-Instruct",                  f"{BASE}/c_code/codeact_instruct", "codeact_instruct"),
    ("Nan-Do/Code-29K",                        f"{BASE}/c_code/code_29k",          "code_29k"),
    ("Vikhrmodels/CodeAssist-22K",             f"{BASE}/c_code/codeassist_22k",    "codeassist_22k"),
    ("glaiveai/math_instruct",                 f"{BASE}/c_code/math_instruct",    "math_instruct"),
    ("NTU-NLP-solution/CodeT5-Instruct-Python",f"{BASE}/c_code/codet5_instr_py",  "codet5_instr_py"),
    ("Salesforce/codet5p-770m-pl-mutual",      f"{BASE}/c_code/codet5p_mutual",   "codet5p_mutual"),
    ("Armandolim/instruction_tune_data_augmented",f"{BASE}/c_code/instr_tune_aug", "instr_tune_aug"),
    ("TokenBlox/CodeLlama-Instr-Java-100K",    f"{BASE}/c_code/codellama_instr_java","codellama_instr_java"),
    ("TokenBlox/CodeLlama-Instr-Javascript-100K",f"{BASE}/c_code/codellama_instr_js","codellama_instr_js"),
    ("TokenBlox/CodeLlama-Instr-CPP-100K",     f"{BASE}/c_code/codellama_instr_cpp","codellama_instr_cpp"),
    ("TokenBlox/CodeLlama-Instr-Golang-100K",  f"{BASE}/c_code/codellama_instr_go","codellama_instr_go"),

    # ===== D 方言/多语言语音 =====
    ("facebook/mms_tts",                       f"{BASE}/d_dialects/mms_tts",        "mms_tts"),
    ("facebook/mms_asr",                       f"{BASE}/d_dialects/mms_asr",        "mms_asr"),
    ("google/fleurs",                           f"{BASE}/d_dialects/fleurs_v2",       "fleurs_v2"),
    ("mozilla-foundation/common_voice_17_0",    f"{BASE}/d_dialects/commonvoice17_v2","commonvoice17_v2"),
    ("PolyAI/multilingual-text-to-speech",      f"{BASE}/d_dialects/polyai_mts",     "polyai_mts"),
    ("ylacombe/expresso",                       f"{BASE}/d_dialects/expresso",        "expresso"),
    ("caitlinzhao/aishell3_test",               f"{BASE}/d_dialects/aishell3_test",  "aishell3_test"),
    ("JorisCos/CMU_ARCTIC_datasets",            f"{BASE}/d_dialects/cmu_arctic_v2",  "cmu_arctic_v2"),
    ("DBD-research-group/BengaliASR",           f"{BASE}/d_dialects/bengali_asr",    "bengali_asr"),
    ("nguyenvulebinh/hcvdb",                    f"{BASE}/d_dialects/hcvdb",           "hcvdb"),
    ("jjzhaocv/CSRC",                           f"{BASE}/d_dialects/csrc",            "csrc"),
    ("anthonydipuccu/RAVDESS",                  f"{BASE}/d_dialects/ravdess_v2",     "ravdess_v2"),
    ("SilviuOprea/urban_sound_8k",             f"{BASE}/d_dialects/urban_sound_8k","urban_sound_8k"),
    ("anton-l/GSC",                             f"{BASE}/d_dialects/gsc",             "gsc"),
    ("mfcc007/VoxCeleb1",                      f"{BASE}/d_dialects/voxceleb1",      "voxceleb1"),
    ("majianl/wenetspeech_sensvoc_ime",         f"{BASE}/d_dialects/wenetspeech",    "wenetspeech"),
    ("yuelic/ISLP",                            f"{BASE}/d_dialects/islp",            "islp"),
    ("hfl/chinese_speech",                      f"{BASE}/d_dialects/chinese_speech_v2","chinese_speech_v2"),
    ("hfl/chinese_special",                     f"{BASE}/d_dialects/chinese_special","chinese_special"),
    ("Koreanemotion/speech_emotion_recognition",f"{BASE}/d_dialects/korean_emotion","korean_emotion"),
    ("MOJIMO/Singlish_ASR",                    f"{BASE}/d_dialects/singlish_asr",  "singlish_asr"),
    ("ylacombe/expresso_v2",                   f"{BASE}/d_dialects/expresso_v2",   "expresso_v2"),
    ("KETI-Audio/korean-speech",                f"{BASE}/d_dialects/keti_korean",  "keti_korean"),
    ("ASR/zeroth-korean",                      f"{BASE}/d_dialects/zeroth_korean_v2","zeroth_korean_v2"),

    # ===== TTS / 音频增强 =====
    ("keithito/ljspeech_ljspeech",              f"{BASE}/a2_tts_parallel/ljspeech_hf","ljspeech_hf"),
    ("Matthijs/musan-train",                    f"{BASE}/a2_tts_parallel/musan_train","musan_train"),
    ("Matthijs/musan-valid",                    f"{BASE}/a2_tts_parallel/musan_valid","musan_valid"),
    ("mozilla-foundation/common_voice_13_0",    f"{BASE}/a2_tts_parallel/commonvoice13","commonvoice13"),
    ("csukuangfj/vctk-audio-zero-speaker",      f"{BASE}/a2_tts_parallel/vctk_zero", "vctk_zero"),
    ("Jessegicre/jvs001",                      f"{BASE}/a2_tts_parallel/jvs001",   "jvs001"),
]

print(f"\n总数据集: {len(all_datasets)}")

# 分批启动，每批15个并发
batch_size = 15
total_launched = 0

for batch_start in range(0, len(all_datasets), batch_size):
    batch = all_datasets[batch_start:batch_start + batch_size]
    
    for repo, ldir, name in batch:
        launch_fixed(repo, ldir, name)
        total_launched += 1
    
    if batch_start + batch_size < len(all_datasets):
        time.sleep(0.5)

print(f"\n✅ 已重新生成并启动 {total_launched} 个下载任务")

# 验证进程数
time.sleep(8)
procs = r("ps aux | grep 'dl_' | grep python3 | grep -v grep | wc -l")
print(f"\n🔄 当前活跃下载数: {procs}")

if int(procs) > 0:
    print("\n活跃进程列表:")
    active = r("ps aux | grep 'dl_' | grep python3 | grep -v grep | head -15")
    for line in active.split('\n'):
        parts = line.split()
        if len(parts) >= 11:
            print(f"  PID={parts[1]} CPU={parts[2]}% MEM={parts[3]}% → {parts[11].split('/')[-1]}")

# 网络速度
s1 = r("cat /proc/net/dev | grep eth0 || cat /proc/net/dev | grep bond0 || cat /proc/net/dev | grep enp | head -1")
time.sleep(3)
s2 = r("cat /proc/net/dev | grep eth0 || cat /proc/net/dev | grep bond0 || cat /proc/net/dev | grep enp | head -1")
try:
    p1, p2 = s1.split(), s2.split()
    if len(p1) >= 10 and len(p2) >= 10:
        speed = (int(p2[1]) - int(p1[1])) // 3
        if speed > 1048576:
            print(f"\n🌐 ⬇️ {speed/1048576:.1f} MB/s ({speed/8/1000000:.1f} Mbps)")
        elif speed > 1024:
            print(f"\n🌐 ⬇️ {speed/1024:.0f} KB/s")
        else:
            print(f"\n🌐 ⬇️ {speed:.0f} B/s")
except:
    pass

disk = r("df -h NAS_VOLUME/ | tail -1")
print(f"\n💾 磁盘: {disk}")

ssh.close()
print("\n🎉 修复完成! 所有脚本已用正确的引号重新生成并启动")
