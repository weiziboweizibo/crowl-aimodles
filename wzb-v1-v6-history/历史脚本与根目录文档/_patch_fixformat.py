import sys
path = '/REDACTED_HOME/minimind-o-master/trainer/train_v52_04b_textonly.py'
with open(path, 'r') as f:
    lines = f.readlines()

new_lines = []
fixed_model = False
fixed_opt = False
for i, line in enumerate(lines):
    # Detect compressed resume code (very long line with 'Resume from checkpoint')
    if (not fixed_model and 'Resume from checkpoint' in line 
        and 'resume_ckpt = None' in line 
        and len(line) > 200):
        resume_lines = [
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
        new_lines.extend(resume_lines)
        fixed_model = True
        print(f"[FIX] Line {i+1}: expanded model resume code ({len(line)} chars)")
    # Detect compressed optimizer restore
    elif (not fixed_opt and 'Restore optimizer state' in line 
          and 'if torch.cuda.is_available()' in line
          and len(line) > 200):
        opt_lines = [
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
        new_lines.extend(opt_lines)
        fixed_opt = True
        print(f"[FIX] Line {i+1}: expanded optimizer restore code ({len(line)} chars)")
    else:
        new_lines.append(line)

with open(path, 'w') as f:
    f.writelines(new_lines)

print(f"\nResult: model_fix={fixed_model}, opt_fix={fixed_opt}")
print(f"Lines: {len(lines)} -> {len(new_lines)}")
print("DONE")
