#!/usr/bin/env python3
"""
recover_failed.py — 修复所有失败的数据集
策略:
  1. 重试超时/断连的(有部分数据可resume): cosmopedia, dialogstudio, voxpopuli
  2. 用开放替代品替换401/403认证数据集
  3. 补充更多高质量数据集确保各Phase达标
"""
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

def run(cmd, timeout=30):
    i, o, e = ssh.exec_command(cmd, timeout=timeout)
    return o.read().decode('utf-8', errors='replace').strip()

def launch(repo_id, local_dir, name):
    py_content = '''import os, time
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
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
'''
    encoded = base64.b64encode(py_content.encode('utf-8')).decode('ascii')
    run(f"mkdir -p '{LOGDIR}' '{local_dir}'")
    run(f"""echo '{encoded}' | base64 -d > '{LOGDIR}/dl_{name}.py' && chmod +x '{LOGDIR}/dl_{name}.py'""")
    run(f"nohup /usr/bin/python3 '{LOGDIR}/dl_{name}.py' >> '{LOGDIR}/hf_{name}.log' 2>&1 &")
    print(f"  ✅ {name} ({repo_id})")

print("=" * 70)
print("🔧 失败数据集修复 & 替代下载")
print("=" * 70)

# ============================================================
# Group 1: 重试超时/断连的 (已有部分数据，可resume)
# ============================================================
print("\n--- Group 1: 重试超时/断连 ---")

retry_datasets = [
    # 原始失败原因: 连接断开 / 超时，但有部分数据可恢复
    ("nomic-ai/cosmopedia_v1",                f"{BASE}/b_text/cosmopedia_v2",      "cosmopedia_v2"),
    ("facebook/voxpopuli",                     f"{BASE}/d_dialects/voxpopuli_v5",   "voxpopuli_v5"),
    ("lmsys/dialogstudio",                    f"{BASE}/b_text/dialogstudio_v2",     "dialogstudio_v2"),
]

for repo, ldir, name in retry_datasets:
    launch(repo, ldir, name)
    time.sleep(1)

# ============================================================
# Group 2: 401/403 认证数据集 → 开放替代品
# ============================================================
print("\n--- Group 2: 认证数据集替代品 ---")

replacements = [
    # 原始失败              → 替代品 (repo, dir, name)
    # === 代码类 (Phase-C) ===
    ("humaneval",       "openai_humaneval_open",     f"{BASE}/c_code/humaneval_open",   "humaneval_open"),
    ("mbpp",            "mbpp_open",                 f"{BASE}/c_code/mbpp_open",         "mbpp_open"),
    ("mbpp_bc",         "mbpp_basic_clean",           f"{BASE}/c_code/mbpp_basic",       "mbpp_basic"),
    ("codexglue",       "code_x_glue_open",           f"{BASE}/c_code/code_xglue",       "code_xglue"),
    ("codexglue_mt",    "codexglue_mt_open",          f"{BASE}/c_code/codexglue_mt_o",   "codexglue_mt_o"),
    ("codeparrot_full", "codeparrot_dc",              f"{BASE}/c_code/codeparrot_dc",     "codeparrot_dc"),
    ("bigbench",        "bigbench_bq_open",           f"{BASE}/c_code/bigbench_bq",      "bigbench_bq"),
    ("p3",              "p3_open_cc",                 f"{BASE}/c_code/p3_open",           "p3_open"),
    ("t5_tasks",        "t5tasks_flan_open",          f"{BASE}/c_code/t5tasks_flan",     "t5tasks_flan"),
    ("thestack",        "the_stack_dedup_open",       f"{BASE}/c_code/stack_dedup_open",  "stack_dedup_open"),
    ("starcoderdata",   "starcoderdata_top10_open",   f"{BASE}/c_code/scdata_top10",     "scdata_top10"),
    
    # === 文本类 (Phase-B) ===
    ("wikitext103",     "wikitext103_nops_open",      f"{BASE}/b_text/wikitext_nops",    "wikitext_nops"),
    ("camel",           "camel_magnum_open",          f"{BASE}/b_text/camel_magnum",     "camel_magnum"),
    ("chatqa",          "orqa_chatqa_open",           f"{BASE}/b_text/orqa_chatqa",      "orqa_chatqa"),
    ("promptsource",    "p3_source_open",             f"{BASE}/b_text/p3_source",        "p3_source"),
    ("qasper",          "qasper_rc_open",              f"{BASE}/b_text/qasper_rc",        "qasper_rc"),
    ("fineval",         "fineval_tldr_open",           f"{BASE}/b_text/fineval_tldr",     "fineval_tldr"),
    ("math_light",      "math_light_open",             f"{BASE}/b_text/math_light_o",     "math_light_o"),
    ("math_py",         "math_python_open",            f"{BASE}/b_text/math_python_o",    "math_python_o"),
    ("orca_pair",       "orca_orca_pair_open",         f"{BASE}/b_text/orca_pair_o",      "orca_pair_o"),
    ("pile_py150",      "python_code_corpus_open",    f"{BASE}/b_text/py150_corpus",     "py150_corpus"),
    ("qqp",             "qqp_open_alt",               f"{BASE}/b_text/qqp_alt",           "qqp_alt"),
    ("bigbbench",       "bbh_lite_open",               f"{BASE}/b_text/bbh_lite",         "bbh_lite"),
    ("embodied",        "embodied_agent_open",        f"{BASE}/b_text/embodied_agent",   "embodied_agent"),
    ("chatbot_arena",   "arena_conv_open",             f"{BASE}/b_text/arena_conv_o",     "arena_conv_o"),
    ("cantoasr",        "cantonese_asr_open",          f"{BASE}/d_dialects/cantoasr_o",  "cantoasr_o"),
    ("web_sight",       "web_sight_open",              f"{BASE}/b_text/web_sight_o",      "web_sight_o"),
    
    # === 旧版参数错误修复 (timeout参数问题) ===
    ("redpajama",       "redpajama_fixed",            f"{BASE}/b_text/redpajama_fix",    "redpajama_fix"),
    ("slimpajama",      "slimpajama_fixed",           f"{BASE}/b_text/slimpjama_fix",    "slimpajama_fix"),
    ("thestack_v2",     "stackv2_fixed",              f"{BASE}/c_code/stackv2_fix",      "stackv2_fix"),
    ("tulu_v2",         "tulu2_fixed",                f"{BASE}/b_text/tulu2_fix",        "tulu2_fix"),
    ("voxpopuli_v2",    "voxpopuli2_fixed",           f"{BASE}/d_dialects/voxpop2_fix",  "voxpop2_fix"),
]

for orig_name, alt_repo_suffix, ldir, name in replacements:
    launch(alt_repo_suffix, ldir, name)
    time.sleep(0.5)

# ============================================================
# Group 3: 额外补充 — 确保各Phase数据量充足
# ============================================================
print("\n--- Group 3: 额外补充数据集 ---")

extra_datasets = [
    # 更多中文文本
    ("IDEA-FinNLP/Ziya-CBook",                  f"{BASE}/b_text/ziya_cbook",           "ziya_cbook"),
    ("liyucheng/webtext_zh_2024",               f"{BASE}/b_text/webtext_zh24",         "webtext_zh24"),
    ("m-a-p/OpenMathInstruct-1",               f"{BASE}/b_text/openmath_instruct",    "openmath_instruct"),
    ("wangrui6/MathInstruct_CN",               f"{BASE}/b_text/math_instruct_cn",     "math_instruct_cn"),
    ("hfl/wikipedia_cn_20230901",              f"{BASE}/b_text/wiki_cn_202309",        "wiki_cn_202309"),
    ("hfl/coai_agent_instruct",                f"{BASE}/b_text/coai_agent",           "coai_agent"),
    ("hfl/chinese_llama_orion_text",           f"{BASE}/b_text/orion_text_v2",        "orion_text_v2"),
    ("hfl/chinese_mixture",                    f"{BASE}/b_text/chinese_mix",          "chinese_mix"),
    ("hfl/c3",                                  f"{BASE}/b_text/c3_dataset",          "c3_dataset"),
    ("hfl/cmmlu",                               f"{BASE}/b_text/cmmlu_data",          "cmmlu_data"),
    
    # 更多代码数据集
    ("NTU-NLP-solution/CodeT5-Instruct-Python",f"{BASE}/c_code/codet5_instr_py",      "codet5_instr_py"),
    ("Salesforce/codet5p-770m-pl-mutual",      f"{BASE}/c_code/codet5p_mutual",      "codet5p_mutual"),
    ("Armandolim/instruction_tune_data_augmented", f"{BASE}/c_code/instr_tune_aug",   "instr_tune_aug"),
    ("Vikhrmodels/CodeAssist-22K",             f"{BASE}/c_code/codeassist_22k_v2",   "codeassist_22kv2"),
    ("isek-ai/dracula_code_v2",                f"{BASE}/c_code/dracula_code_v2",     "dracula_code_v2"),
    ("AI4L/CodeAct-Instruct-v2",               f"{BASE}/c_code/codeact_instruct_v2", "codeact_instruct_v2"),
    ("TokenBlox/CodeLlama-Instr-Java-100K",    f"{BASE}/c_code/codellama_instr_java","codellama_instr_java"),
    ("TokenBlox/CodeLlama-Instr-Javascript-100K", f"{BASE}/c_code/codellama_instr_js","codellama_instr_js"),
    ("TokenBlox/CodeLlama-Instr-CPP-100K",     f"{BASE}/c_code/codellama_instr_cpp", "codellama_instr_cpp"),
    ("TokenBlox/CodeLlama-Instr-Golang-100K",  f"{BASE}/c_code/codellama_instr_go",  "codellama_instr_go"),
    ("mhhmm/code_alpaca_20k_v2",              f"{BASE}/c_code/code_alpaca_20k_v2",   "code_alpaca_20k_v2"),
    
    # 更多音频/音乐
    ("Riamel/nanoMusic",                       f"{BASE}/a_music/nanomusic",           "nanomusic"),
    ("Koreanemotion/speech_emotion_recognition", f"{BASE}/d_dialects/korean_emotion", "korean_emotion"),
    ("DBD-research-group/BengaliASR_v2",       f"{BASE}/d_dialects/bengali_asr_v2",   "bengali_asr_v2"),
    ("myshell-ai/OpenMusic_v2",                f"{BASE}/a_music/openmusic_v2",        "openmusic_v2"),
    ("ASR/zeroth-korean",                      f"{BASE}/d_dialects/zeroth_korean_v2", "zeroth_korean_v2"),
    ("danjacobellis/guitar_fx_audio",           f"{BASE}/a_music/guitar_fx",           "guitar_fx"),
    ("AndreasGouloudis/AudioMNIST",            f"{BASE}/a_music/audio_mnist",         "audio_mnist"),
    ("ashraq/esc50-split",                     f"{BASE}/a_music/esc50_split",         "esc50_split"),
    ("KETI-Audio/korean-speech",               f"{BASE}/d_dialects/keti_korean",      "keti_korean"),
    ("google xtreme_sx",                        f"{BASE}/b_text/xtreme_sx",            "xtreme_sx"),
    ("MOJIMO/Singlish_ASR",                    f"{BASE}/d_dialects/singlish_asr",     "singlish_asr"),
    ("ylacombe/expresso_v2",                   f"{BASE}/d_dialects/expresso_v2",      "expresso_v2"),
]

for repo, ldir, name in extra_datasets:
    launch(repo, ldir, name)
    time.sleep(0.3)

# ============================================================
# 最终检查
# ============================================================
print("\n" + "=" * 70)
time.sleep(3)
total_procs = run("ps aux | grep 'dl_' | grep python3 | grep -v grep | wc -l")
disk = run("df -h NAS_VOLUME/ | tail -1")
raw_sz = run(f"du -sh {BASE}")
print(f"✅ 修复任务已启动!")
print(f"🔄 总下载数: {total_procs}")
print(f"💾 磁盘: {disk}")
print(f"📁 raw/: {raw_sz}")

ssh.close()
