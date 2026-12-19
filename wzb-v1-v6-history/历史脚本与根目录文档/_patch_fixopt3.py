import sys
path = '/REDACTED_HOME/minimind-o-master/trainer/train_v52_04b_textonly.py'
with open(path, 'r') as f:
    lines = f.readlines()

new_lines = []
for i, line in enumerate(lines):
    # Find the compressed optimizer restore line by content, not line number
    if ('Restore optimizer state' in line and 'resume_ckpt is not None' in line 
        and 'gpu_mem_after' in line and len(line) > 200):
        replacement = [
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
            '    if torch.cuda.is_available():',
            '        gpu_mem_after = torch.cuda.memory_allocated() / 1e9',
            '        total_gpu = torch.cuda.get_device_properties(0).total_memory / 1e9',
            '        print(f"\\n[VRAM] After init: {gpu_mem_after:.1f}G / {total_gpu:.1f}G ({gpu_mem_after/total_gpu*100:.1f}%)")',
            '',
        ]
        new_lines.extend(replacement)
        print(f"[FIX3] Line {i+1}: fixed opt restore ({len(line)} chars)")
    else:
        new_lines.append(line)

with open(path, 'w') as f:
    f.writelines(new_lines)

print(f"Lines: {len(lines)} -> {len(new_lines)}")
print("DONE")
