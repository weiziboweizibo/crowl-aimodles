import paramiko

NAS = "REDACTED_NAS_HOST"
USER = "REDACTED_USER"
PASS = "REDACTED_PASSWORD"

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(NAS, username=USER, password=PASS, timeout=15)

def r(cmd, t=15):
    try:
        i, o, e = ssh.exec_command(cmd, timeout=t)
        return o.read().decode('utf-8', errors='replace').strip()
    except:
        return "(timeout)"

print("=== 验证hf-mirror上实际存在的repo ===\n")

test_repos = [
    ("matthijs/musan-train", "MUSAN-TTS"),
    ("keithito/ljspeech_ljspeech", "LJSpeech"),
    ("anton-l/GSC", "Google Speech Commands"),
    ("DiscoResearch/DiffusionAudioSet", "Diffusion AudioSet"),
    ("merve/audioset_sl", "AudioSet SL"),
    ("ghilhot/freesound-audio-tagging-2023", "Freesound 2023"),
    ("PolyAI/multilingual-text-to-speech", "PolyAI MTS"),
    ("ylacombe/expresso", "Expresso emotion"),
    ("csukuangfj/vctk-audio-zero-speaker", "VCTK Zero"),
    ("JorisCos/CMU_ARCTIC_datasets", "CMU ARCTIC"),
    ("danSereal/coraa", "CORAA Portuguese"),
    ("Rizwan-ml/speech_commands", "Speech Commands v2"),
    ("agkphysics/AudioSLM", "AudioSLM"),
    ("sashavol/musicnet", "MusicNet"),
    ("MathieuHerb/jamendo_audio", "Jamendo Audio"),
    ("dbdm44/fma_large", "FMA Large"),
    ("myshell-ai/OpenMusic", "OpenMusic"),
    ("Riamel/nanoMusic", "NanoMusic"),
    ("ashraq/esc50-split", "ESC-50"),
    ("AndreasGouloudis/AudioMNIST", "Audio MNIST"),
    ("SilviuOprea/urban_sound_8k", "UrbanSound8K"),
    ("anthonydipuccu/RAVDESS", "RAVDESS"),
    ("mfcc007/VoxCeleb1", "VoxCeleb1"),
    ("KETI-Audio/korean-speech", "KETI Korean"),
    ("MOJIMO/Singlish_ASR", "Singlish ASR"),
    ("hfl/chinese_speech", "Chinese Speech (hfl)"),
    ("hfl/chinese_special", "Chinese Special (hfl)"),
    ("caitlinzhao/aishell3_test", "AISHELL-3"),
    ("jjzhaocv/CSRC", "CSRC Chinese"),
    ("DBD-research-group/BengaliASR", "Bengali ASR"),
    ("nguyenvulebinh/hcvdb", "HCVDB Vietnamese"),
    # 代码类
    ("loubnabnl/codeparrot-clean", "CodeParrot Clean"),
    ("SkyPilot/codealpaca_v1", "CodeAlpaca v1"),
    ("mhhmm/code_alpaca_20k", "Code Alpaca 20k"),
    ("open-codelabs/codexgrids", "CodexGrids"),
    ("bigcoding/leetcode-contests", "LeetCode Contests"),
    ("greffly/leetcode-solutions-python3", "LeetCode Python3"),
    ("NTU-NLP-solution/CoT-Collection", "CoT Collection"),
    ("THUDM/CodeGeeX-QA", "CodeGeeX QA"),
    ("TokenBlox/CodeLlama-Instr-Python-100K", "CodeLlama-Py"),
    ("isek-ai/dracula_code", "Dracula Code"),
    ("AI4L/CodeAct-Instruct", "CodeAct Instruct"),
    ("Nan-Do/Code-29K", "Code-29K"),
    ("Vikhrmodels/CodeAssist-22K", "CodeAssist-22K"),
    ("glaiveai/math_instruct", "Math Instruct"),
    ("NTU-NLP-solution/CodeT5-Instruct-Python", "CodeT5-Instr-Py"),
    ("Salesforce/codet5p-770m-pl-mutual", "CodeT5P Mutual"),
]

for repo, label in test_repos:
    py_cmd = 'from huggingface_hub import HfApi;api=HfApi(endpoint="https://hf-mirror.com");'
    py_cmd += f'try:api.dataset_info(repo_id="{repo}");print("OK")'
    py_cmd += f'except Exception as e:print("FAIL:"+str(e)[:80])'
    
    check = r(f'/usr/bin/python3 -c "{py_cmd}" 2>&1')
    icon = "✅" if "OK" in check else "❌"
    reason = ""
    if "FAIL" in check:
        reason = check.replace("FAIL:", "")[:60]
    print(f"  {icon} {label:30s} {repo:45s} {reason}")

ssh.close()
