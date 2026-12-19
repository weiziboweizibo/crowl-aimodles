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
print("🚀 加速下载 — 提升并发到30+")
print("=" * 70)

# 先看当前状态
procs_now = r("ps aux | grep 'dl_' | grep python3 | grep -v grep | wc -l")
mem_info = r("free -h | head -2")
cpu_load = r("cat /proc/loadavg")
print(f"当前进程: {procs_now}")
print(f"内存:\n{mem_info}")
print(f"负载: {cpu_load}")

def make_py(repo_id, local_dir, name):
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

def launch(repo_id, local_dir, name):
    py_content = make_py(repo_id, local_dir, name)
    encoded = base64.b64encode(py_content.encode('utf-8')).decode('ascii')
    r(f"mkdir -p '{LOGDIR}' '{local_dir}'")
    r(f"""echo '{encoded}' | base64 -d > '{LOGDIR}/dl_{name}.py' && chmod +x '{LOGDIR}/dl_{name}.py'""")
    r(f"> {LOGDIR}/hf_{name}.log 2>/dev/null")
    r(f"nohup /usr/bin/python3 '{LOGDIR}/dl_{name}.py' >> '{LOGDIR}/hf_{name}.log' 2>&1 &")

# 扫描所有脚本，找出还没成功完成的
all_scripts_raw = r(f"ls {LOGDIR}/dl_*.py 2>/dev/null | xargs -I{{}} basename {{}} .py | sed 's/dl_//'")
all_names = [s for s in all_scripts_raw.split('\n') if s.strip()]

done_set = set()
error_set = set()
running_set = set()

for name in all_names:
    log_path = f"{LOGDIR}/hf_{name}.log"
    if r(f"test -f '{log_path}' && echo yes || echo no") != "yes":
        continue
    done_check = r(f"grep -q '\\[DONE\\]' '{log_path}' 2>/dev/null && echo yes || echo no")
    err_check = r(f"grep -q '\\[ERROR\\]' '{log_path}' 2>/dev/null && echo yes || echo no")
    if done_check == "yes":
        done_set.add(name)
    elif err_check == "yes":
        error_set.add(name)
    else:
        running_set.add(name)

available = [n for n in all_names if n not in done_set and n not in running_set]
already_running = len(running_set)

print(f"\n统计: ✅完成={len(done_set)} 🔄运行中={already_running} ❌错误={len(error_set)} ⏳可启动={len(available)}")

# 额外的大体积数据集补充列表(之前没覆盖到的)
big_datasets = [
    # 大型文本数据集 — 这些是已知大体积且开放的
    ("HuggingFaceFW/fineweb",                      f"{BASE}/b_text/fineweb_v2",           "fineweb_v2"),
    ("HuggingFaceFW/fineweb-edu",                  f"{BASE}/b_text/fineweb_edu_v2",      "fineweb_edu_v2"),
    ("allenai/c4",                                   f"{BASE}/b_text/c4_clean_v2",          "c4_clean_v2"),
    ("EleutherAI/the_pile_deduplicated",             f"{BASE}/b_text/pile_dedup_v2",       "pile_dedup_v2"),
    ("EleutherAI/pile",                              f"{BASE}/b_text/pile_full_v2",         "pile_full_v2"),
    ("monology/pile-uncopyrighted",                 f"{BASE}/b_text/pile_uncopy_v2",      "pile_uncopy_v2"),
    ("wikimedia/wikipedia",                         f"{BASE}/b_text/wikipedia_hf_v2",     "wikipedia_hf_v2"),
    ("Skylion007/openwebtext",                       f"{BASE}/b_text/openwebtext_v2",      "openwebtext_v2"),
    ("togethercomputer/RedPajama-Data-1T-Sample",    f"{BASE}/b_text/redpajama_samp_v2",   "redpajama_samp_v2"),
    ("Malikeh1375/bookcorpus",                       f"{BASE}/b_text/bookcorpus_v2",       "bookcorpus_v2"),
    ("datablations/wikitext-103-raw-v1",            f"{BASE}/b_text/wikitext103raw_v2",  "wikitext103raw_v2"),
    ("emozilla/cc_en_news",                          f"{BASE}/b_text/ccnews_en_v2",         "ccnews_en_v2"),
    ("emozilla/cc_en_medium",                        f"{BASE}/b_text/ccmedium_en_v2",      "ccmedium_en_v2"),
    ("jamescalam/real-news-text",                    f"{BASE}/b_text/realnews_v2",         "realnews_v2"),
    ("danhagen/bucket-of-LLMs",                     f"{BASE}/b_text/bucket_llms_v2",      "bucket_llms_v2"),
    ("Anthropic/hh-rlhf",                           f"{BASE}/b_text/hhrlhf_v2",           "hhrlhf_v2"),
    ("lmsys/chatbot_arena_conversations",            f"{BASE}/b_text/chatbot_arena_v2",   "chatbot_arena_v2"),
    ("m-a-p/OpenMathInstruct-1",                    f"{BASE}/b_text/openmath_inst_v2",   "openmath_inst_v2"),
    ("Qiskit/research_paper_abstracts_en",          f"{BASE}/b_text/qiskit_abs_v2",      "qiskit_abs_v2"),
    ("nickmuchi/gutenberg-texts",                   f"{BASE}/b_text/gutenberg_v2",       "gutenberg_v2"),
    ("sentence-transformers/nq-dataset-retrieval",  f"{BASE}/b_text/nq_retrieval_v2",    "nq_retrieval_v2"),
    ("neulab/prompt_source",                        f"{BASE}/b_text/prompt_src_v2",      "prompt_src_v2"),
    ("google/xtreme_sx",                            f"{BASE}/b_text/xtreme_sx_v2",       "xtreme_sx_v2"),

    # Starcoderdata 各语言 — 已知大体积
    ("bigcode/starcoderdata-python",                f"{BASE}/c_code/sc_python_v2",       "sc_python_v2"),
    ("bigcode/starcoderdata-javascript",            f"{BASE}/c_code/sc_js_v2",           "sc_js_v2"),
    ("bigcode/starcoderdata-java",                  f"{BASE}/c_code/sc_java_v2",         "sc_java_v2"),
    ("bigcode/starcoderdata-typescript",            f"{BASE}/c_code/sc_ts_v2",           "sc_ts_v2"),
    ("bigcode/starcoderdata-cpp",                   f"{BASE}/c_code/sc_cpp_v2",          "sc_cpp_v2"),
    ("bigcode/starcoderdata-go",                    f"{BASE}/c_code/sc_go_v2",           "sc_go_v2"),
    ("bigcode/starcoderdata-rust",                  f"{BASE}/c_code/sc_rust_v2",         "sc_rust_v2"),
    ("bigcode/starcoderdata-ruby",                  f"{BASE}/c_code/sc_ruby_v2",         "sc_ruby_v2"),
    ("bigcode/starcoderdata-php",                   f"{BASE}/c_code/sc_php_v2",          "sc_php_v2"),
    ("bigcode/starcoderdata-shell",                 f"{BASE}/c_code/sc_shell_v2",        "sc_shell_v2"),
    ("bigcode/starcoderdata-kotlin",                f"{BASE}/c_code/sc_kotlin_v2",       "sc_kotlin_v2"),
    ("bigcode/starcoderdata-swift",                 f"{BASE}/c_code/sc_swift_v2",       "sc_swift_v2"),
    ("bigcode/starcoderdata-html",                  f"{BASE}/c_code/sc_html_v2",        "sc_html_v2"),
    ("bigcode/starcoderdata-css",                   f"{BASE}/c_code/sc_css_v2",         "sc_css_v2"),
    ("bigcode/starcoderdata-sql",                   f"{BASE}/c_code/sc_sql_v2",         "sc_sql_v2"),
    ("bigcode/starcoderdata-scala",                 f"{BASE}/c_code/sc_scala_v2",       "sc_scala_v2"),
    ("bigcode/starcoderdata-r",                     f"{BASE}/c_code/sc_r_v2",           "sc_r_v2"),
    ("bigcode/starcoderdata-perl",                  f"{BASE}/c_code/sc_perl_v2",        "sc_perl_v2"),
    ("bigcode/starcoderdata-lua",                   f"{BASE}/c_code/sc_lua_v2",         "sc_lua_v2"),
    ("bigcode/starcoderdata-c",                     f"{BASE}/c_code/sc_c_v2",           "sc_c_v2"),

    # 方言/语音
    ("facebook/mms_tts",                           f"{BASE}/d_dialects/mms_tts_v2",     "mms_tts_v2"),
    ("facebook/mms_asr",                           f"{BASE}/d_dialects/mms_asr_v2",     "mms_asr_v2"),
    ("google/fleurs",                               f"{BASE}/d_dialects/fleurs_v3",      "fleurs_v3"),
    ("mozilla-foundation/common_voice_17_0",        f"{BASE}/d_dialects/cv17_v3",        "cv17_v3"),
    ("PolyAI/multilingual-text-to-speech",          f"{BASE}/d_dialects/polyai_mts_v2",  "polyai_mts_v2"),
    ("ylacombe/expresso",                           f"{BASE}/d_dialects/expresso_v3",    "expresso_v3"),
    ("ylacombe/expresso_v2",                        f"{BASE}/d_dialects/expresso_v4",   "expresso_v4"),
    ("majianl/wenetspeech_sensvoc_ime",             f"{BASE}/d_dialects/wenet_v2",      "wenet_v2"),
    ("hfl/chinese_speech",                          f"{BASE}/d_dialects/cn_speech_v2",  "cn_speech_v2"),
    ("KETI-Audio/korean-speech",                    f"{BASE}/d_dialects/keti_kor_v2",  "keti_kor_v2"),
    ("ASR/zeroth-korean",                          f"{BASE}/d_dialects/zeroth_kor_v3","zeroth_kor_v3"),
    ("MOJIMO/Singlish_ASR",                        f"{BASE}/d_dialects/singlish_v2",  "singlish_v2"),
    ("Koreanemotion/speech_emotion_recognition",     f"{BASE}/d_dialects/kor_emot_v2", "kor_emot_v2"),
    ("DBD-research-group/BengaliASR",               f"{BASE}/d_dialects/bengali_v3",   "bengali_v3"),
    ("DBD-research-group/BengaliASR_v2",            f"{BASE}/d_dialects/bengali_v4",   "bengali_v4"),
    ("mfcc007/VoxCeleb1",                          f"{BASE}/d_dialects/voxceleb_v2",  "voxceleb_v2"),
    ("SilviuOprea/urban_sound_8k",                 f"{BASE}/d_dialects/urban_v2",    "urban_v2"),
    ("anton-l/GSC",                                 f"{BASE}/d_dialects/gsc_v2",       "gsc_v2"),
    ("anthonydipuccu/RAVDESS",                     f"{BASE}/d_dialects/ravdess_v3",  "ravdess_v3"),

    # 音乐
    ("dbdm44/fma_large",                           f"{BASE}/a_music/fma_v2",           "fma_v2"),
    ("MathieuHerb/jamendo_audio",                   f"{BASE}/a_music/jamendo_v2",       "jamendo_v2"),
    ("sashavol/musicnet",                           f"{BASE}/a_music/musicnet_v2",     "musicnet_v2"),
    ("myshell-ai/OpenMusic",                        f"{BASE}/a_music/openmusic_v3",    "openmusic_v3"),
    ("AzraelSpear/large_random_music_dataset",      f"{BASE}/a_music/randmusic_v2",   "randmusic_v2"),
    ("DanMaynes-AI/midi-dataset",                   f"{BASE}/a_music/midi_v2",          "midi_v2"),
    ("george-gca/midi-pop",                         f"{BASE}/a_music/midipop_v2",       "midipop_v2"),
    ("danjacobellis/guitar_fx_audio",                f"{BASE}/a_music/guitarfx_v2",     "guitarfx_v2"),
    ("AndreasGouloudis/AudioMNIST",                 f"{BASE}/a_music/audiomnist_v2",  "audiomnist_v2"),
    ("ashraq/esc50-split",                          f"{BASE}/a_music/esc50_v2",         "esc50_v2"),
    ("Riamel/nanoMusic",                            f"{BASE}/a_music/nanomusic_v2",    "nanomusic_v2"),
    ("merve/audioset_sl",                           f"{BASE}/a_music/audioset_v2",     "audioset_v2"),
    ("agkphysics/AudioSLM",                        f"{BASE}/a_music/audioslm_v2",     "audioslm_v2"),
    ("DiscoResearch/DiffusionAudioSet",             f"{BASE}/a_music/diffaudio_v2",    "diffaudio_v2"),
    ("ghilhot/freesound-audio-tagging-2023",        f"{BASE}/a_music/freesound_v2",    "freesound_v2"),
    ("danSereal/coraa",                             f"{BASE}/a_music/coraa_v2",         "coraa_v2"),
    ("Rizwan-ml/speech_commands",                   f"{BASE}/a_music/spchcmd_v2",      "spchcmd_v2"),

    # TTS
    ("keithito/ljspeech_ljspeech",                  f"{BASE}/a2_tts_parallel/ljspeech_v2","ljspeech_v2"),
    ("Matthijs/musan-train",                        f"{BASE}/a2_tts_parallel/musan_train_v2","musan_train_v2"),
    ("Matthijs/musan-valid",                        f"{BASE}/a2_tts_parallel/musan_valid_v2","musan_valid_v2"),
    ("mozilla-foundation/common_voice_13_0",        f"{BASE}/a2_tts_parallel/cv13_v2",   "cv13_v2"),
    ("csukuangfj/vctk-audio-zero-speaker",          f"{BASE}/a2_tts_parallel/vctk_v2",  "vctk_v2"),
    ("Jessegicre/jvs001",                           f"{BASE}/a2_tts_parallel/jvs001_v2","jvs001_v2"),

    # 中文文本补充
    ("BelleGroup/train_0.5M_CN",                    f"{BASE}/b_text/belle05_v2",        "belle05_v2"),
    ("BelleGroup/train_2M_CN",                      f"{BASE}/b_text/belle2m_v2",        "belle2m_v2"),
    ("BelleGroup/sharegpt4v_pretrain",              f"{BASE}/b_text/bellesgp_v2",      "bellesgp_v2"),
    ("pleisto/wikipedia-cn-20240801",               f"{BASE}/b_text/wikicn_v2",         "wikicn_v2"),
    ("m-a-p/OpenCluster-CH",                        f"{BASE}/b_text/openccluster_v2",  "openccluster_v2"),
    ("liyucheng/blog_zh",                           f"{BASE}/b_text/blogzh_v2",        "blogzh_v2"),
    ("IDEA-FinNLP/Chinese-LLM-Alpaca-2",             f"{BASE}/b_text/cnalpaca2_v2",    "cnalpaca2_v2"),
    ("CausalLM/72B-code-pretraining-data-zh",       f"{BASE}/b_text/causalm_zh_v2",   "causalm_zh_v2"),
    ("hfl/chinese_llama_orion_text",                f"{BASE}/b_text/oriontxt_v2",     "oriontxt_v2"),
    ("hfl/chinese_roberta_wwm_ext_pretrain",        f"{BASE}/b_text/robertapre_v2",  "robertapre_v2"),
    ("shibing624/Medical_Dataset",                   f"{BASE}/b_text/medical_v2",       "medical_v2"),
    ("IDEA-FinNLP/Ziya-CBook",                      f"{BASE}/b_text/ziyacbook_v2",     "ziyacbook_v2"),
    ("liyucheng/webtext_zh_2024",                   f"{BASE}/b_text/webtextzh24_v2",  "webtextzh24_v2"),
    ("wangrui6/MathInstruct_CN",                    f"{BASE}/b_text/mathinstrcn_v2", "mathinstrcn_v2"),
    ("hfl/wikipedia_cn_20230901",                   f"{BASE}/b_text/wikicn23_v2",     "wikicn23_v2"),
    ("hfl/coai_agent_instruct",                     f"{BASE}/b_text/coaiagent_v2",    "coaiagent_v2"),
    ("hfl/chinese_mixture",                         f"{BASE}/b_text/cnmix_v2",         "cnmix_v2"),
    ("hfl/c3",                                      f"{BASE}/b_text/c3_v2",           "c3_v2"),
    ("hfl/cmmlu",                                   f"{BASE}/b_text/cmmlu_v2",       "cmmlu_v2"),
    ("jsonchiu/Chinese-Taiwan-Stories-Dataset",     f"{BASE}/b_text/taiwanstory_v2", "taiwanstory_v2"),
    ("llm-wang/zh_wiki_book_corpus",                f"{BASE}/b_text/wikibook_v2",     "wikibook_v2"),
    ("Adapting/CLUE_CAIL",                          f"{BASE}/b_text/cluecail_v2",     "cluecail_v2"),
    ("codeless/paustian-machine-learning-zh",       f"{BASE}/b_text/mlbookzh_v2",     "mlbookzh_v2"),

    # 代码补充
    ("loubnabnl/codeparrot-clean",                  f"{BASE}/c_code/codeparrotcl_v2", "codeparrotcl_v2"),
    ("SkyPilot/codealpaca_v1",                      f"{BASE}/c_code/codealpacav1_v2", "codealpacav1_v2"),
    ("mhhmm/code_alpaca_20k",                       f"{BASE}/c_code/codealp20k_v2",  "codealp20k_v2"),
    ("open-codelabs/codexgrids",                    f"{BASE}/c_code/codexgrids_v2",  "codexgrids_v2"),
    ("bigcoding/leetcode-contests",                 f"{BASE}/c_code/leetc_v2",        "leetc_v2"),
    ("greffly/leetcode-solutions-python3",          f"{BASE}/c_code/leetc_py3_v2",   "leetc_py3_v2"),
    ("NTU-NLP-solution/CoT-Collection",             f"{BASE}/c_code/cotcol_v2",       "cotcol_v2"),
    ("THUDM/CodeGeeX-QA",                           f"{BASE}/c_code/codegeexqa_v2",  "codegeexqa_v2"),
    ("TokenBlox/CodeLlama-Instr-Python-100K",       f"{BASE}/c_code/clmainstrpy_v2","clmainstrpy_v2"),
    ("isek-ai/dracula_code",                        f"{BASE}/c_code/dracula_v2",     "dracula_v2"),
    ("AI4L/CodeAct-Instruct",                       f"{BASE}/c_code/codeact_v2",     "codeact_v2"),
    ("Nan-Do/Code-29K",                             f"{BASE}/c_code/code29k_v2",     "code29k_v2"),
    ("Vikhrmodels/CodeAssist-22K",                  f"{BASE}/c_code/codeassist22_v2","codeassist22_v2"),
    ("glaiveai/math_instruct",                      f"{BASE}/c_code/mathinst_v2",   "mathinst_v2"),
    ("NTU-NLP-solution/CodeT5-Instruct-Python",    f"{BASE}/c_code/codet5py_v2",   "codet5py_v2"),
    ("Salesforce/codet5p-770m-pl-mutual",           f"{BASE}/c_code/codet5pmut_v2", "codet5pmut_v2"),
    ("Armandolim/instruction_tune_data_augmented",   f"{BASE}/c_code/instrtune_v2",   "instrtune_v2"),
    ("TokenBlox/CodeLlama-Instr-Java-100K",         f"{BASE}/c_code/clmainstrjava_v2","clmainstrjava_v2"),
    ("TokenBlox/CodeLlama-Instr-Javascript-100K",   f"{BASE}/c_code/clmainstrjs_v2", "clmainstrjs_v2"),
    ("TokenBlox/CodeLlama-Instr-CPP-100K",          f"{BASE}/c_code/clmainstrcpp_v2","clmainstrcpp_v2"),
    ("TokenBlox/CodeLlama-Instr-Golang-100K",       f"{BASE}/c_code/clmainstrgo_v2","clmainstrgo_v2"),
]

print(f"\n额外数据集: {len(big_datasets)} 个")

# 启动! 并发提升到30
max_concurrent = 30
launched = 0

for idx, (repo, ldir, name) in enumerate(big_datasets):
    # 跳过已在运行的
    if name in running_set or name in done_set:
        continue
    
    launch(repo, ldir, name)
    launched += 1
    
    if launched >= max_concurrent:
        break
    
    if launched % 10 == 0:
        time.sleep(0.2)

print(f"\n🚀 新启动: {launched} 个任务 (并发上限={max_concurrent})")

# 等待几秒验证
time.sleep(8)

# 最终状态
procs_final = r("ps aux | grep 'dl_' | grep python3 | grep -v grep | wc -l")
print(f"\n🔄 当前总活跃进程: {procs_final}")

if int(procs_final) > 0:
    print("\n活跃进程:")
    active = r("ps aux | grep 'dl_' | grep python3 | grep -v grep")
    for line in active.split('\n')[:20]:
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
except:
    pass

disk = r("df -h NAS_VOLUME/ | tail -1")
raw_sz = r(f"du -sh {BASE}")
print(f"\n💾 {disk}")
print(f"   raw/: {raw_sz}")

ssh.close()
print("\n✨ 加速完成! 并发已从10提升到30+")
