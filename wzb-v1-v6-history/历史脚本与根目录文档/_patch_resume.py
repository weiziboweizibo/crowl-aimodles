import sys
path = '/REDACTED_HOME/minimind-o-master/trainer/train_v52_04b_textonly.py'
with open(path, 'r') as f:
    content = f.read()

# === Change 1: 添加 --resume 参数 (如果还没添加) ===
if '--resume' not in content:
    old_max_samples = """    parser.add_argument('--max_samples_per_epoch', type=int, default=None,
                        help='Max samples per epoch (None=unlimited, for subsampling large datasets)')
    args = parser.parse_args()"""
    new_max_samples = """    parser.add_argument('--max_samples_per_epoch', type=int, default=None,
                        help='Max samples per epoch (None=unlimited, for subsampling large datasets)')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint file to resume training from')
    args = parser.parse_args()"""
    assert old_max_samples in content, "ERROR: old_max_samples not found!"
    content = content.replace(old_max_samples, new_max_samples)
    print("[1/4] Added --resume argument")
else:
    print("[1/4] --resume already exists, skipping")

# === Change 2: 在模型创建后、Optimizer前插入加载checkpoint逻辑 ===
old_model_section = """    model = MiniMindCTMBriLLM_TextOnly_04B(config).to(device)

    # 梯度检查点"""

new_model_section = """    model = MiniMindCTMBriLLM_TextOnly_04B(config).to(device)

    # === Resume from checkpoint ===
    resume_ckpt = None
    if args.resume:
        resume_path = args.resume
    else:
        import glob as _glob
        _interrupt_ckpts = sorted(
            _glob.glob(os.path.join(save_dir, 'interrupt_*.pt')),
            key=os.path.getmtime, reverse=True
        )
        resume_path = _interrupt_ckpts[0] if _interrupt_ckpts else None
        if resume_path:
            print(f"\\n[RESUME] Auto-detected interrupt: {resume_path}")

    if resume_path and os.path.exists(resume_path):
        print(f"[RESUME] Loading checkpoint: {resume_path}")
        resume_ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(resume_ckpt['model_state_dict'])
        print(f"[RESUME] Weights loaded. step={resume_ckpt.get('global_step','?')} epoch={resume_ckpt.get('epoch','?')+1}")
    elif resume_path:
        print(f"[WARN] Resume path not found: {resume_path}, starting fresh")

    # 梯度检查点"""

assert old_model_section in content, "ERROR: old_model_section not found!"
content = content.replace(old_model_section, new_model_section)
print("[2/4] Added resume logic after model creation")

# === Change 3: 在scheduler后恢复optimizer状态和调整scheduler ===
old_scheduler_section = """    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=max(100, 5000 // args.gradient_accumulation_steps), eta_min=args.lr * 0.1
    )

    if torch.cuda.is_available():"""

new_scheduler_section = """    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=max(100, 5000 // args.gradient_accumulation_steps), eta_min=args.lr * 0.1
    )

    # === Restore optimizer state & advance scheduler ===
    if resume_ckpt is not None:
        if 'optimizer_state_dict' in resume_ckpt:
            optimizer.load_state_dict(resume_ckpt['optimizer_state_dict'])
            print("[RESUME] Optimizer state restored")
        _rs = resume_ckpt.get('global_step', 0)
        for _i in range(_rs):
            scheduler.step()
        print(f"[RESUME] Scheduler advanced to step {_rs} (lr={scheduler.get_last_lr()[0]:.2e})")

    if torch.cuda.is_available():"""

assert old_scheduler_section in content, "ERROR: old_scheduler_section not found!"
content = content.replace(old_scheduler_section, new_scheduler_section)
print("[3/4] Added optimizer/scheduler restore logic")

# === Change 4: 从checkpoint恢复全局训练变量 ===
old_globals = """    best_loss = float('inf')
    step_best_loss = float('inf')
    nan_count = 0
    grad_accum_counter = 0
    global_step = 0
    samples_seen = 0
    epoch_times = []"""

new_globals = """    best_loss = float('inf')
    step_best_loss = float('inf')
    nan_count = 0
    grad_accum_counter = 0

    if resume_ckpt is not None:
        global_step = resume_ckpt.get('global_step', 0)
        samples_seen = resume_ckpt.get('samples_seen', 0)
        print(f"[RESUME] Restored: global_step={global_step}, samples_seen={samples_seen}")
    else:
        global_step = 0
        samples_seen = 0

    epoch_times = []"""

assert old_globals in content, "ERROR: old_globals not found!"
content = content.replace(old_globals, new_globals)
print("[4/4] Added global variable restore logic")

with open(path, 'w') as f:
    f.write(content)

print("PATCH_OK - Resume support added!")
