import sys
path = '/REDACTED_HOME/minimind-o-master/trainer/train_v52_04b_textonly.py'
with open(path, 'r') as f:
    content = f.read()

# === 修复: 全局变量恢复逻辑 ===
old_globals = """    global_step = 0
    best_loss = float('inf')
    nan_count = 0
    grad_accum_counter = 0
    samples_seen = 0

    if torch.cuda.is_available():"""

new_globals = """    # 从checkpoint恢复或初始化
    if resume_ckpt is not None:
        global_step = resume_ckpt.get('global_step', 0)
        samples_seen = resume_ckpt.get('samples_seen', 0)
        print(f"[RESUME] Restored: global_step={global_step}, samples_seen={samples_seen}")
    else:
        global_step = 0
        samples_seen = 0

    best_loss = float('inf')
    nan_count = 0
    grad_accum_counter = 0

    if torch.cuda.is_available():"""

assert old_globals in content, "ERROR: old_globals not found!"
content = content.replace(old_globals, new_globals)
print("[4/4] Added global variable restore logic")

with open(path, 'w') as f:
    f.write(content)

print("PATCH_OK!")
