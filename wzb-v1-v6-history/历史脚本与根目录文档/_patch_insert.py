import sys
path = '/REDACTED_HOME/minimind-o-master/trainer/train_v52_04b_textonly.py'
with open(path, 'r') as f:
    lines = f.readlines()

# 找到 "model = MiniMindCTMBriLLM_TextOnly_04B(config).to(device)" 所在行
resume_code = [
    '',
    '    # === Resume from checkpoint ===',
    '    resume_ckpt = None',
    '    if args.resume:',
    '        resume_path = args.resume',
    '    else:',
    "        import glob as _glob",
    "        _interrupt_ckpts = sorted(",
    "            _glob.glob(os.path.join(save_dir, 'interrupt_*.pt')),",
    '            key=os.path.getmtime, reverse=True',
    '        )',
    "        resume_path = _interrupt_ckpts[0] if _interrupt_ckpts else None",
    '        if resume_path:',
    '            print(f"\\n[RESUME] Auto-detected interrupt: {resume_path}")',
    '',
    '    if resume_path and os.path.exists(resume_path):',
    '        print(f"[RESUME] Loading checkpoint: {resume_path}")',
    '        resume_ckpt = torch.load(resume_path, map_location=device, weights_only=False)',
    "        model.load_state_dict(resume_ckpt['model_state_dict'])",
    '        print(f"[RESUME] Weights loaded. step={resume_ckpt.get(\'global_step\',\'?\')} epoch={resume_ckpt.get(\'epoch\',\'?\')+1}")',
    '    elif resume_path:',
    '        print(f"[WARN] Resume path not found: {resume_path}, starting fresh")',
    '',
]

inserted_model = False
inserted_scheduler = False
new_lines = []
for i, line in enumerate(lines):
    new_lines.append(line)
    # 在 model = ...to(device) 后插入
    if not inserted_model and 'model = MiniMindCTMBriLLM_TextOnly_04B(config).to(device)' in line:
        new_lines.extend(resume_code)
        inserted_model = True
        print(f"[INSERT] Resume code after line {i+1} (model creation)")

    # 在 scheduler = torch.optim... 的 } 后、if torch.cuda 前插入optimizer restore
    if not inserted_scheduler and 'CosineAnnealingWarmRestarts' in line and ')' in line:
        # 下一行应该是空行或 if torch.cuda
        # 先添加这个行，然后在后面插入
        pass

# 第二遍：处理scheduler后的optimizer恢复
final_lines = []
inserted_opt = False
for i, line in enumerate(new_lines):
    final_lines.append(line)
    # scheduler的右括号行之后
    if (not inserted_opt and 
        'CosineAnnealingWarmRestarts' in ''.join(new_lines[max(0,i-3):i+1]) and
        line.strip() == ')' and
        i+1 < len(new_lines) and new_lines[i+1].strip().startswith('if torch.cuda.is_available')):
        opt_code = [
            '',
            '    # === Restore optimizer state & advance scheduler ===',
            '    if resume_ckpt is not None:',
            "        if 'optimizer_state_dict' in resume_ckpt:",
            '            optimizer.load_state_dict(resume_ckpt[\'optimizer_state_dict\'])',
            '            print("[RESUME] Optimizer state restored")',
            '        _rs = resume_ckpt.get(\'global_step\', 0)',
            '        for _i in range(_rs):',
            '            scheduler.step()',
            '        print(f"[RESUME] Scheduler advanced to step {_rs} (lr={scheduler.get_last_lr()[0]:.2e}")',
            '',
        ]
        final_lines.extend(opt_code)
        inserted_opt = True
        print(f"[INSERT] Optimizer restore after line {i+1}")

with open(path, 'w') as f:
    f.writelines(final_lines)

print(f"\nResult: model_resume={inserted_model}, opt_restore={inserted_opt}")
print(f"Total lines: {len(lines)} -> {len(final_lines)}")
print("DONE")
