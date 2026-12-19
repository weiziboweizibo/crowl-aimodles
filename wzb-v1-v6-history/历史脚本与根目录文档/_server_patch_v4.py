import os, re, glob as _glob

path = '/REDACTED_HOME/minimind-o-master/trainer/train_v52_04b_textonly.py'
bak = path + '.bak'

# Use this for literal \n in generated code (avoids escape corruption)
NL = chr(92) + 'n'

# Step 1: Restore
os.system('cp %s %s' % (bak, path))
with open(path, 'r') as f:
    c = f.read()
print("Step 1: Restored (%d bytes)" % len(c))
changes = 0

# Step 2: save_interval 1800 -> 60
c = c.replace('_save_interval = 1800', '_save_interval = 60')
print("Step 2: OK")
changes += 1

# Step 3: Insert _cleanup_checkpoints via regex (consumes full docstring line)
pat3 = r'(    def _save_interrupt_checkpoint\(\):\s+""".*?""")'
cleanup_body = []
cleanup_body.append('    def _cleanup_checkpoints(max_keep_newest=10, max_keep_best=10):')
cleanup_body.append('        """Auto cleanup: keep newest N + best loss N checkpoints"""')
cleanup_body.append('        ckpt_files = []')
cleanup_body.append('        for fp in _glob.glob(os.path.join(save_dir, "*.pt")):')
cleanup_body.append('            try:')
cleanup_body.append('                sz = os.path.getsize(fp)')
cleanup_body.append('                if sz < 1048576:')
cleanup_body.append('                    continue')
cleanup_body.append('                name = os.path.basename(fp)')
cleanup_body.append('                loss_val = float("inf")')
cleanup_body.append('                try:')
cleanup_body.append('                    cd = torch.load(fp, map_location="cpu", weights_only=False)')
cleanup_body.append('                    lv = cd.get("loss", float("inf"))')
cleanup_body.append('                    if isinstance(lv, (int, float)):')
cleanup_body.append('                        loss_val = float(lv)')
cleanup_body.append('                except Exception:')
cleanup_body.append('                    pass')
cleanup_body.append('                mtime = os.path.getmtime(fp)')
cleanup_body.append('                ckpt_files.append({"path": fp, "name": name,')
cleanup_body.append('                                   "loss": loss_val, "mtime": mtime})')
cleanup_body.append('            except OSError:')
cleanup_body.append('                continue')
cleanup_body.append('        total = len(ckpt_files)')
cleanup_body.append('        if total <= max_keep_newest + max_keep_best:')
cleanup_body.append('            return 0')
cleanup_body.append('        by_time = sorted(ckpt_files, key=lambda x: x["mtime"], reverse=True)')
cleanup_body.append('        keep_newest = set(x["path"] for x in by_time[:max_keep_newest])')
cleanup_body.append('        valid = [x for x in ckpt_files if x["loss"] != float("inf")]')
cleanup_body.append('        by_loss = sorted(valid, key=lambda x: x["loss"])')
cleanup_body.append('        keep_best = set(x["path"] for x in by_loss[:max_keep_best])')
cleanup_body.append('        keep = keep_newest | keep_best')
cleanup_body.append('        deleted = 0')
cleanup_body.append('        for item in ckpt_files:')
cleanup_body.append('            if item["path"] not in keep:')
cleanup_body.append('                try:')
cleanup_body.append('                    os.remove(item["path"])')
cleanup_body.append('                    deleted += 1')
cleanup_body.append('                    msg = "[CLEANUP] Deleted %s (loss=%.4f) [%d kept]" % (')
cleanup_body.append('                        item["name"], item["loss"], len(keep))')
cleanup_body.append('                    print(msg, flush=True)')
cleanup_body.append('                    loss_log_file.write(msg + ' + "'" + NL + "'" + ')')
cleanup_body.append('                except OSError:')
cleanup_body.append('                    pass')
cleanup_body.append('        return deleted')
cleanup_body.append('')
new3 = '\n'.join(cleanup_body) + '\n\\1'
c3, n3 = re.subn(pat3, new3, c)
if n3 > 0:
    c = c3
    print("Step 3: OK")
    changes += 1
else:
    print("Step 3: WARN - pattern not matched")

# Step 4: cleanup call after [SAVE]
idx = c.find('[SAVE]')
if idx >= 0:
    le = c.find('\n', idx)
    sl = c[idx:le]
    if '_cleanup_checkpoints' not in sl:
        c = c.replace(sl, sl + '\n        _cleanup_checkpoints()')
        print("Step 4: OK")
        changes += 1

# Step 5: full log path
old5 = "loss_log_path = './training_loss.log'"
new5 = "loss_log_path = './training_loss.log'\n_full_log_path = './training_v52_04b_textonly.log'\ntry:\n    _full_log_file = open(_full_log_path, 'a', buffering=1)\nexcept Exception:\n    _full_log_file = None"
c = c.replace(old5, new5)
print("Step 5: OK")
changes += 1

# Step 6: Replace separator print with _log def
old6 = 'print(f"\\n{chr(61)*80}")\n    print(" STARTING TRAINING'
if old6 not in c:
    # Try alternative patterns
    for p in ["print(f\"\\n{'='*80}\")\n    print(\" STARTING TRAINING"]:
        if p in c:
            old6 = p
            break
log_func_lines = []
log_func_lines.append('def _log(msg):')
log_func_lines.append('        print(msg, flush=True)')
log_func_lines.append('        loss_log_file.write(msg + ' + "'" + NL + "'" + ')')
log_func_lines.append('        if "_full_log_file" in dir() and _full_log_file is not None:')
log_func_lines.append('            try:')
log_func_lines.append('                _full_log_file.write(msg + ' + "'" + NL + "'" + ')')
log_func_lines.append('            except Exception:')
log_func_lines.append('                pass')
log_func_lines.append('    _log(f("\\n" + "=" * 80))')
log_func_lines.append('    print(" STARTING TRAINING')
new6 = '\n'.join(log_func_lines)
if old6 and old6 in c:
    c = c.replace(old6, new6)
    print("Step 6: OK")
    changes += 1
else:
    print("Step 6: WARN - anchor not found")

# Step 7: print -> _log
for s, r in [('print(" STARTING TRAINING', '_log(" STARTING TRAINING'),
             ('print("  (', '_log("  ('),
             ('print(f"\\n[Epoch', '_log(f"\\n[Epoch'),
             ('print(" TRAINING COMPLETE")', '_log(" TRAINING COMPLETE")')]:
    if s in c:
        c = c.replace(s, r)
print("Step 7: OK")
changes += 1

# Step 8: step_best_loss init
old8 = '    for epoch in range(args.epochs):'
if old8 in c and 'step_best_loss' not in c.split(old8)[0][-100:]:
    c = c.replace(old8, "    step_best_loss = float('inf')\n\n" + old8, 1)
    print("Step 8: OK")
    changes += 1

# Step 9: per-step best saving
old9 = '            loss_val = loss.item()'
if old9 in c and 'best_step' not in c.split(old9)[0][:200]:
    new9 = old9 + '\n\n            # Per-step best loss checkpoint\n            if loss_val < step_best_loss:\n                step_best_loss = loss_val\n                _save_checkpoint(\'best_step\', current_loss=step_best_loss)'
    c = c.replace(old9, new9, 1)
    print("Step 9: OK")
    changes += 1

# Write
with open(path, 'w') as f:
    f.write(c)

# Syntax check
import py_compile
try:
    py_compile.compile(path, doraise=True)
    print("\n=== SYNTAX OK === (%d changes)" % changes)
except py_compile.PyCompileError as e:
    print("\nSYNTAX ERROR: %s" % e)

# Summary
for kw in ["_cleanup_checkpoints(", "_full_log_path", "_log(",
           "training_v52_04b_textonly.log", "step_best_loss",
           "best_step", "_save_interval = 60"]:
    print("  %-45s : %d" % (kw, c.count(kw)))

print("PATCH_DONE")
