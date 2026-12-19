import sys
path = '/REDACTED_HOME/minimind-o-master/trainer/train_v52_04b_textonly.py'
with open(path, 'r') as f:
    content = f.read()

# === Change 1: 添加 --ppl_eval_every 参数 ===
old_arg = """    parser.add_argument('--val_eval_steps', type=int, default=50,
                        help='Max validation steps per epoch for PPL eval (0=unlimited)')
    parser.add_argument('--max_samples_per_epoch', type=int, default=None,"""

new_arg = """    parser.add_argument('--val_eval_steps', type=int, default=50,
                        help='Max validation steps per epoch for PPL eval (0=unlimited)')
    parser.add_argument('--ppl_eval_every', type=int, default=200,
                        help='Evaluate PPL every N global_steps during training (0=disable, only at epoch end)')
    parser.add_argument('--max_samples_per_epoch', type=int, default=None,"""

assert old_arg in content, "ERROR: old_arg not found!"
content = content.replace(old_arg, new_arg)
print("[1/2] Added --ppl_eval_every argument")

# === Change 2: 在 log_every 块之后、定时保存之前插入周期性PPL评估 ===
old_block = """                    loss_log_file.write(msg + '\\n')

                # 定时保存：每30分钟"""

new_block = """                    loss_log_file.write(msg + '\\n')

                # 周期性PPL评估：每 ppl_eval_every 步（中途评估用较少步数加速）
                if args.ppl_eval_every > 0 and global_step > 0 and global_step % args.ppl_eval_every == 0 and val_loader is not None:
                    print(f'  [Mid-Eval] Step {global_step} PPL evaluation...', flush=True)
                    t_me = time.time()
                    mid_eval_steps = min(args.val_eval_steps, 20) if args.val_eval_steps > 0 else 20
                    mid_ppl, mid_batches = evaluate_ppl(
                        model, val_loader, device,
                        precision=args.precision,
                        max_eval_steps=mid_eval_steps,
                    )
                    me_time = time.time() - t_me
                    mid_ppl_str = f'{mid_ppl:.2f}' if mid_ppl < 1e10 else f'{mid_ppl:.2e}'
                    msg = (f'  [Mid-Eval] Step {global_step} PPL={mid_ppl_str} | Batches={mid_batches} | Time={me_time:.1f}s')
                    print(msg, flush=True)
                    loss_log_file.write(msg + '\\n')

                # 定时保存：每30分钟"""

assert old_block in content, "ERROR: old_block not found!"
content = content.replace(old_block, new_block)
print("[2/2] Added periodic PPL eval logic in training loop")

with open(path, 'w') as f:
    f.write(content)

print("PATCH_OK")
