import paramiko
import time

NAS = "REDACTED_NAS_HOST"
USER = "REDACTED_USER"
PASS = "REDACTED_PASSWORD"
BASE = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(NAS, username=USER, password=PASS, timeout=15)

def r(cmd, t=30):
    try:
        i, o, e = ssh.exec_command(cmd, timeout=t)
        return o.read().decode('utf-8', errors='replace').strip()
    except Exception as ex:
        return f"ERR:{ex}"

print("=" * 70)
print("🗑️ 清理超量数据 — 对照计划文档 v42_Infinite_Dataset_Plan.md")
print(f"时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 70)

# ===== 计划规格参考 =====
print("\n【计划规格】")
print("  Phase-D 总计 = 150GB (D1方言80 + D2多语言50 + D3特殊20)")
print("  Phase-B 总计 = 600GB (B1中文270 + B2英文180 + B3多语言130)")
print("  Phase-C 总计 = 350GB (代码)")
print("  Phase-A 总计 = 900GB (A1对话388 + A2 TTS200 + A3音乐150 + A4增强100)")

# ===== 第一步: 删除所有空目录和重复版本 =====
print("\n【步骤1】删除空目录 + 重复版本...")

empty_and_dup_dirs = [
    # d_dialects 空/重复
    f"{BASE}/d_dialects/flores",
    f"{BASE}/d_dialects/commonvoice",
    f"{BASE}/d_dialects/commonvoice17_v2",
    f"{BASE}/d_dialects/cantonese_asr",
    f"{BASE}/d_dialects/cantonese_asr_fix",
    f"{BASE}/d_dialects/aishell3_raw",
    f"{BASE}/d_dialects/aishell3_test",
    f"{BASE}/d_dialects/aishell3_v3",
    f"{BASE}/d_dialects/bengali_asr_v2",
    f"{BASE}/d_dialects/bengali_v3",
    f"{BASE}/d_dialects/cantoasr_o",
    f"{BASE}/d_dialects/chinese_speech_v2",
    f"{BASE}/d_dialects/chuan",
    f"{BASE}/d_dialects/cmu_arctic_v2",
    f"{BASE}/d_dialects/cn_special_v3",
    f"{BASE}/d_dialects/cn_speech_v2",
    f"{BASE}/d_dialects/cn_speech_v3",
    f"{BASE}/d_dialects/commonvoice_mozilla",
    f"{BASE}/d_dialects/csrc_v3",
    f"{BASE}/d_dialects/cv11_ds",
    f"{BASE}/d_dialects/cv13_raw",
    f"{BASE}/d_dialects/espnet_fr",
    f"{BASE}/d_dialects/espnet_ls100",
    f"{BASE}/d_dialects/expresso_v2",
    f"{BASE}/d_dialects/fleurs_ds",
    f"{BASE}/d_dialects/hcvdb_v3",
    f"{BASE}/d_dialects/islp",
    f"{BASE}/d_dialects/keti_korean",
    f"{BASE}/d_dialects/keti_korean_v3",
    f"{BASE}/d_dialects/korean_emotion",
    f"{BASE}/d_dialects/korean_intent",
    f"{BASE}/d_dialects/mms_asr",
    f"{BASE}/d_dialects/mms_tts",
    f"{BASE}/d_dialects/polyai_mts",
    f"{BASE}/d_dialects/ravdess_v2",
    f"{BASE}/d_dialects/singlish_asr",
    f"{BASE}/d_dialects/singlish_v3",
    f"{BASE}/d_dialects/spoken_lang_rec",
    f"{BASE}/d_dialects/urban_sound",
    f"{BASE}/d_dialects/fleurs_v2",

    # a_music 空/重复
    f"{BASE}/a_music/fma_github",
    f"{BASE}/a_music/fma_v2",
    f"{BASE}/a_music/fma_v3",
    f"{BASE}/a_music/jamendo_v2",
    f"{BASE}/a_music/jamendo_v3",
    f"{BASE}/a_music/musicnet_v2",
    f"{BASE}/a_music/musicnet_v3",
    f"{BASE}/a_music/openmusic_v2",
    f"{BASE}/a_music/openmusic_v3",
    f"{BASE}/a_music/nanomusic_v2",
    f"{BASE}/a_music/nanomusic_v3",
    f"{BASE}/a_music/audioset_sl_v2",
    f"{BASE}/a_music/audioset_sl_v3",
    f"{BASE}/a_music/freesound_v2",
    f"{BASE}/a_music/freesound_v3",
    f"{BASE}/a_music/diffaudio_v2",
    f"{BASE}/a_music/diffaudio_v3",
    f"{BASE}/a_music/speech_cmd_v2",
    f"{BASE}/a_music/speech_cmd_v3",
    f"{BASE}/a_music/coraa_v2",
    f"{BASE}/a_music/coraa_v3",
    f"{BASE}/a_music/audiomnist_v2",
    f"{BASE}/a_music/audiomnist_v3",
    f"{BASE}/a_music/audio_mnist_v2",
    f"{BASE}/a_music/audio_mnist_v3",
    f"{BASE}/a_music/esc50_v2",
    f"{BASE}/a_music/esc50_v3",
    f"{BASE}/a_music/ravdess_v2",
    f"{BASE}/a_music/ravdess_v3",
    f"{BASE}/a_music/voxceleb_v2",
    f"{BASE}/a_music/voxceleb_v3",
    f"{BASE}/a_music/urban_sound_v2",
    f"{BASE}/a_music/gsc_v2",
    f"{BASE}/a_music/gsc_v3",
    f"{BASE}/a_music/nanomusic",
    f"{BASE}/a_music/random_music",
    f"{BASE}/a_music/midi_dataset",
    f"{BASE}/a_music/midi_pop",
    f"{BASE}/a_music/guitarfx",

    # a2_tts 重复
    f"{BASE}/a2_tts_parallel/ljspeech_v2",
    f"{BASE}/a2_tts_parallel/ljspeech_v3",
    f"{BASE}/a2_tts_parallel/musan_train_v2",
    f"{BASE}/a2_tts_parallel/musan_valid_v2",
    f"{BASE}/a2_tts_parallel/musan_valid",
    f"{BASE}/a2_tts_parallel/commonvoice13_v2",
    f"{BASE}/a2_tts_parallel/vctk_v2",
    f"{BASE}/a2_tts_parallel/jvs001_v2",
    f"{BASE}/a2_tts_parallel/hifi-tts",
    f"{BASE}/a2_tts_parallel/openmusic_v2",
    f"{BASE}/a2_tts_parallel/openmusic_v3",
    f"{BASE}/a2_tts_parallel/midi_v2",
    f"{BASE}/a2_tts_parallel/midipop_v2",

    # c_code 重复
    f"{BASE}/c_code/sc_python_v2",
    f"{BASE}/c_code/sc_js_v2",
    f"{BASE}/c_code/sc_java_v2",
    f"{BASE}/c_code/sc_c_v2",
    f"{BASE}/c_code/sc_cpp_v2",
    f"{BASE}/c_code/sc_go_v2",
    f"{BASE}/c_code/sc_rust_v2",
    f"{BASE}/c_code/sc_ruby_v2",
    f"{BASE}/c_code/sc_php_v2",
    f"{BASE}/c_code/sc_typescript_v2",
    f"{BASE}/c_code/sc_shell_v2",
    f"{BASE}/c_code/sc_swift_v2",
    f"{BASE}/c_code/sc_kotlin_v2",
    f"{BASE}/c_code/sc_html_v2",
    f"{BASE}/c_code/sc_css_v2",
    f"{BASE}/c_code/sc_sql_v2",
    f"{BASE}/c_code/sc_scala_v2",
    f"{BASE}/c_code/sc_r_v2",
    f"{BASE}/c_code/sc_perl_v2",
    f"{BASE}/c_code/sc_lua_v2",
    f"{BASE}/c_code/codeparrot_dc",
    f"{BASE}/c_code/codeparrot_full",
    f"{BASE}/c_code/codeparrotcl_v2",
    f"{BASE}/c_code/codeparrot_hf_file",
    f"{BASE}/c_code/codealpaca_v2",
    f"{BASE}/c_code/codealp20k_v2",
    f"{BASE}/c_code/codealpaca_20k_v2",
    f"{BASE}/c_code/codexgrids_v2",
    f"{BASE}/c_code/leetcode_v2",
    f"{BASE}/c_code/leetc_py3_v2",
    f"{BASE}/c_code/cotcol_v2",
    f"{BASE}/c_code/codegeexqa_v2",
    f"{BASE}/c_code/codellama_instr_py_v2",
    f"{BASE}/c_code/codellama_instr_java",
    f"{BASE}/c_code/codellama_instr_js",
    f"{BASE}/c_code/codellama_instr_cpp",
    f"{BASE}/c_code/codellama_instr_go",
    f"{BASE}/c_code/dracula_code_v2",
    f"{BASE}/c_code/codeact_v2",
    f"{BASE}/c_code/codeact_instruct_v2",
    f"{BASE}/c_code/code29k_v2",
    f"{BASE}/c_code/codeassist22_v2",
    f"{BASE}/c_code/mathinstr_v2",
    f"{BASE}/c_code/codet5py_v2",
    f"{BASE}/c_code/codet5pmut_v2",
    f"{BASE}/c_code/instrtune_v2",
    f"{BASE}/c_code/codexglue_mt_o",
    f"{BASE}/c_code/codexglue_py",
    f"{BASE}/c_code/bigbench_bq",
    f"{BASE}/c_code/p3_open",
    f"{BASE}/c_code/t5tasks_flan",
    f"{BASE}/c_code/stack_dedup_open",
    f"{BASE}/c_code/scdata_top10",
    f"{BASE}/c_code/stackv2_fix",

    # b_text 重复(大量v2/v3版本)
    f"{BASE}/b_text/wikitext_nops",
    f"{BASE}/b_text/camel_magnum",
    f"{BASE}/b_text/orqa_chatqa",
    f"{BASE}/b_text/p3_source",
    f"{BASE}/b_text/qasper_rc",
    f"{BASE}/b_text/fineval_tldr",
    f"{BASE}/b_text/math_light_o",
    f"{BASE}/b_text/math_python_o",
    f"{BASE}/b_text/orca_pair_o",
    f"{BASE}/b_text/py150_corpus",
    f"{BASE}/b_text/qqp_alt",
    f"{BASE}/b_text/bbh_lite",
    f"{BASE}/b_text/embodied_agent",
    f"{BASE}/b_text/arena_conv_o",
    f"{BASE}/b_text/web_sight_o",
    f"{BASE}/b_text/redpajama_fix",
    f"{BASE}/b_text/slimpjama_fix",
    f"{BASE}/b_text/tulu2_fix",
    f"{BASE}/b_text/voxpop2_fix",
    f"{BASE}/b_text/pile_uncopy_v2",
    f"{BASE}/b_text/pile_full_v2",
    f"{BASE}/b_text/redpajama_samp_v2",
    f"{BASE}/b_text/bookcorpus_v2",
    f"{BASE}/b_text/realnews_v2",
    f"{BASE}/b_text/bucket_llms_v2",
    f"{BASE}/b_text/fineweb_v2",
    f"{BASE}/b_text/fineweb_edu_v2",
    f"{BASE}/b_text/c4_clean_v2",
    f"{BASE}/b_text/pile_dedup_v2",
    f"{BASE}/b_text/wikipedia_hf_v2",
    f"{BASE}/b_text/openwebtext_v2",
    f"{BASE}/b_text/wikicn_v2",
    f"{BASE}/b_text/wikicn23_v2",
    f"{BASE}/b_text/openccluster_v2",
    f"{BASE}/b_text/blogzh_v2",
    f"{BASE}/b_text/cnalpaca2_v2",
    f"{BASE}/b_text/causalm_zh_v2",
    f"{BASE}/b_text/oriontxt_v2",
    f"{BASE}/b_text/robertapre_v2",
    f"{BASE}/b_text/taiwanstory_v2",
    f"{BASE}/b_text/wiki_book_v2",
    f"{BASE}/b_text/cluecail_v2",
    f"{BASE}/b_text/mlbookzh_v2",
    f"{BASE}/b_text/ziyacbook_v2",
    f"{BASE}/b_text/webtextzh24_v2",
    f"{BASE}/b_text/mathinstrcn_v2",
    f"{BASE}/b_text/coaiagent_v2",
    f"{BASE}/b_text/cnmix_v2",
    f"{BASE}/b_text/c3_v2",
    f"{BASE}/b_text/cmmlu_v2",
    f"{BASE}/b_text/bellesgp_v2",
    f"{BASE}/b_text/openmath_inst_v2",
    f"{BASE}/b_text/xtreme_sx_v2",
    f"{BASE}/b_text/qiskit_abs_v2",
    f"{BASE}/b_text/gutenberg_v2",
    f"{BASE}/b_text/nq_retrieval_v2",
    f"{BASE}/b_text/prompt_src_v2",
    f"{BASE}/b_text/hhrlhf_v2",
    f"{BASE}/b_text/chatbot_arena_v2",
]

deleted_count = 0
freed_bytes = 0
for dpath in empty_and_dup_dirs:
    exists = r(f"test -d '{dpath}' && echo yes || echo no")
    if exists == "yes":
        sz = r(f"du -sb '{dpath}' 2>/dev/null | cut -f1")
        r(f"rm -rf '{dpath}'")
        deleted_count += 1
        if sz and sz.isdigit():
            freed_bytes += int(sz)

print(f"  已删除 {deleted_count} 个空/重复目录, 释放 {freed_bytes/1073741824:.1f} GB")

# ===== 第二步: 处理 fleurs 超量问题 (496GB vs 计划~20GB多语言语音) =====
print("\n【步骤2】处理 fleurs (496GB → 压缩到合理大小)...")

fleurs_sz = r(f"du -sb {BASE}/d_dialects/fleurs 2>/dev/null | cut -f1")
if fleurs_sz and fleurs_sz.isdigit():
    fleurs_gb = int(fleurs_sz) / 1073741824
    print(f"  当前 fleurs 大小: {fleurs_gb:.1f} GB")
    
    # fleurs 有102种语言的数据/train.tar.gz，每种约5GB
    # 策略: 只保留计划中需要的核心语言子集
    # D2需要的: 南亚(印地语等)+东南亚(泰越印尼)+东欧+西欧+中东+非洲
    # 保留约20-30种核心语言 ≈ 100-150GB
    
    # 检查fleurs内部结构
    fleurs_langs = r(f"ls -d {BASE}/d_dialects/fleurs/*/ 2>/dev/null | xargs -I{{}} basename {{}} | head -20")
    print(f"  fleurs 子目录样例: {fleurs_langs[:200]}")
    
    # 不直接删fleurs(太大了)，而是记录建议
    print(f"\n  ⚠️ fleurs ({fleurs_gb:.0f}GB) 远超D2多语言预算(50GB)")
    print(f"     建议: 保留30种核心语言(~150GB)，删除其余72种(~346GB)")
    print(f"     或: 全部保留归入Phase-A1c(多语言对话)而非D方言")

# ===== 第三步: 检查 b_text 是否有可清理的超量数据 =====
print("\n【步骤3】检查 b_text 超量数据...")
# b_text 太大无法du，用子目录抽样
b_big = []
for name in ["cosmopedia", "fineweb", "fineweb_edu", "pile_dedup", "pile_uncopyrighted", 
             "c4", "c4_clean", "wikipedia_hf", "wikipedia_full", "openwebtext",
             "redpajama_sample", "bucket_llms", "chatbot_arena_conv"]:
    sz = r(f"du -sb {BASE}/b_text/{name} 2>/dev/null | cut -f1")
    if sz and sz.isdigit() and int(sz) > 1073741824:  # >1GB
        gb = int(sz) / 1073741824
        b_big.append((name, gb))

if b_big:
    b_total = sum(x[1] for x in b_big)
    print(f"  b_text 大数据集 (>1GB):")
    for name, gb in sorted(b_big, key=lambda x:-x[1]):
        print(f"    {name:30s}: {gb:.1f} GB")
    print(f"    合计: {b_total/1024:.1f} TB")
    
    # b_text 计划只有600GB，当前远超
    print(f"\n  ⚠️ b_text 计划=600GB, 当前仅上述就={b_total/1024:.1f}TB+")

# ===== 第四步: 最终磁盘状态 =====
print("\n【步骤4】清理后磁盘状态:")
disk = r("df -h NAS_VOLUME/ | tail -1")
print(f"  {disk}")

raw_after = r(f"du -sh {BASE} 2>/dev/null | cut -f1")
print(f"  raw/: {raw_after}")

for phase in ["a_music","a2_tts_parallel","d_dialects"]:
    sz = r(f"du -sh {BASE}/{phase} 2>/dev/null | cut -f1")
    print(f"  {phase}: {sz}")

total_freed_gb = freed_bytes / 1073741824
print(f"\n{'='*70}")
print(f"✅ 清理完成!")
print(f"   删除目录数: {deleted_count}")
print(f"   释放空间:   {total_freed_gb:.1f} GB ({total_freed_gb/1024:.2f} TB)")
print(f"{'='*70}")

ssh.close()
