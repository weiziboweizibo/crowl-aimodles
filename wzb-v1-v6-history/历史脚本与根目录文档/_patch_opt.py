import sys
path = '/REDACTED_HOME/minimind-o-master/trainer/train_v52_04b_textonly.py'
with open(path, 'r') as f:
    lines = f.readlines()

# 在第634行 (if torch.cuda.is_available()，scheduler后的第一个) 之前插入optimizer restore
new_lines = []
for i, line in enumerate(lines):
    # Line 634 (0-indexed: 633) is "    if torch.cuda.is_available():" after scheduler
    if i == 633 and 'if torch.cuda.is_available()' in line:
        opt_code = [
            '',
            '    # === Restore optimizer state & advance scheduler ===',
            '    if resume_ckpt is not None:',
            "        if 'optimizer_state_dict' in resume_ckpt:",
            "            optimizer.load_state_dict(resume_ckpt['optimizer_state_dict'])",
            '            print("[RESUME] Optimizer state restored")',
            '        _rs = resume_ckpt.get("global_step", 0)',
            '        for _i in range(_rs):',
            '            scheduler.step()',
            '        print(f"[RESUME] Scheduler advanced to step {_rs} (lr={scheduler.get_last_lr()[0]:.2e}")',
            '',
        ]
        new_lines.extend(opt_code)
        print(f"[INSERT] Optimizer restore before line {i+1}")
    new_lines.append(line)

with open(path, 'w') as f:
    f.writelines(new_lines)

print(f"Total lines: {len(lines)} -> {len(new_lines)}")
print("DONE")
