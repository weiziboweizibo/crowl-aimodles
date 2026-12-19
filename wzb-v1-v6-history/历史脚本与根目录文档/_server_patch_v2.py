import os, re, glob as _glob

# === Step 1: Restore from backup ===
path = '/REDACTED_HOME/minimind-o-master/trainer/train_v52_04b_textonly.py'
bak = path + '.bak'
os.system('cp %s %s' % (bak, path))
print("Step 1: Restored from backup")

with open(path, 'r') as f:
    c = f.read()
orig_len = len(c)

# === Step 2: Save interval 1800 -> 60 ===
c = c.replace('_save_interval = 1800', '_save_interval = 60')
print("Step 2: save_interval=60")

# === Step 3: Add _cleanup_checkpoints before _save_interrupt_checkpoint ===
old3 = '    def _save_interrupt_checkpoint():\n        """'
new3 = '''    def _save_interrupt_checkpoint():
        """Save checkpoint on interrupt"""
        _save_checkpoint('interrupt')

    def _cleanup_checkpoints(max_keep_newest=10, max_keep_best=10):
        """Auto cleanup: keep newest N + best loss N checkpoints"""
        ckpt_files = []
        for fp in _glob.glob(os.path.join(save_dir, "*.pt")):
            try:
                sz = os.path.getsize(fp)
                if sz < 1048576:
                    continue
                name = os.path.basename(fp)
                loss_val = float("inf")
                try:
                    cd = torch.load(fp, map_location="cpu", weights_only=False)
                    lv = cd.get("loss", float("inf"))
                    if isinstance(lv, (int, float)):
                        loss_val = float(lv)
                except Exception:
                    pass
                mtime = os.path.getmtime(fp)
                ckpt_files.append({"path": fp, "name": name,
                                   "loss": loss_val, "mtime": mtime})
            except OSError:
                continue

        total = len(ckpt_files)
        if total <= max_keep_newest + max_keep_best:
            return 0

        by_time = sorted(ckpt_files, key=lambda x: x["mtime"], reverse=True)
        keep_newest = set(x["path"] for x in by_time[:max_keep_newest])

        valid = [x for x in ckpt_files if x["loss"] != float("inf")]
        by_loss = sorted(valid, key=lambda x: x["loss"])
        keep_best = set(x["path"] for x in by_loss[:max_keep_best])

        keep = keep_newest | keep_best
        deleted = 0
        for item in ckpt_files:
            if item["path"] not in keep:
                try:
                    os.remove(item["path"])
                    deleted += 1
                    msg = "[CLEANUP] Deleted %s (loss=%.4f) [%d total, kept %d]" % (
                        item["name"], item["loss"], total, len(keep))
                    print(msg, flush=True)
                    loss_log_file.write(msg + "\\n")
                except OSError:
                    pass
        return deleted

    '''
if old3 in c:
    c = c.replace(old3, new3)
    print("Step 3: _cleanup_checkpoints added")
else:
    print("WARNING: Step 3 - could not find _save_interrupt_checkpoint anchor")

# === Step 4: Add cleanup call after each _save_checkpoint line ===
idx = c.find('[SAVE]')
if idx >= 0:
    line_end = c.find('\\n', idx)
    save_line = c[idx:line_end]
    if '_cleanup_checkpoints' not in save_line:
        c = c.replace(save_line, save_line + '\\n        _cleanup_checkpoints()')
        print("Step 4: cleanup call added after [SAVE]")

# === Step 5: Add full log path after loss_log_path ===
old5 = "loss_log_path = './training_loss.log'"
new5 = '''loss_log_path = './training_loss.log'
_full_log_path = './training_v52_04b_textonly.log'
try:
    _full_log_file = open(_full_log_path, 'a', buffering=1)
except Exception:
    _full_log_file = None'''
c = c.replace(old5, new5)
print("Step 5: full log path added")

# === Step 6: Add _log helper - replace the separator print line ===
# Find the exact separator print line
sep_print = None
for pat in ['print(f("\\n" + "=" * 80))', 'print(f("\\n""" + "=" * 80 + """"))',
            'print(f"\\n" + "=" * 80)', 'print(f"\\n", "=" * 80)',
            'print(f"\\n{chr(61)*80}")']:
    if pat in c:
        sep_print = pat
        break

if not sep_print:
    # Try to find it dynamically
    idx = c.find('print(f"\\n')
    if idx >= 0:
        end = c.find('")', idx)
        if end >= 0:
            sep_print = c[idx:end+2]

if sep_print:
    new6 = '''def _log(msg):
        print(msg, flush=True)
        loss_log_file.write(msg + "\\n")
        if "_full_log_file" in dir() and _full_log_file is not None:
            try:
                _full_log_file.write(msg + "\\n")
            except Exception:
                pass
    _log(f("\\n" + "=" * 80))'''
    c = c.replace(sep_print, new6)
    print("Step 6: _log helper added (replaced: %s)" % repr(sep_print[:40]))
else:
    print("WARNING: Step 6 - could not find separator print")

# === Step 7: Replace key prints with _log ===
replacements = [
    ('print(" STARTING TRAINING', '_log(" STARTING TRAINING'),
    ('print("  (', '_log("  ('),
    ('print(f"\\n[Epoch', '_log(f"\\n[Epoch'),
    ('print(" TRAINING COMPLETE")', '_log(" TRAINING COMPLETE")'),
]
for old_s, new_s in replacements:
    c = c.replace(old_s, new_s)
print("Step 7: print->_log replacements done (%d patterns)" % len(replacements))

# === Step 8: Add step_best_loss init before training loop ===
old8 = '    for epoch in range(args.num_epochs):'
new8 = '''    step_best_loss = float('inf')

    for epoch in range(args.num_epochs):'''
if old8 in c and 'step_best_loss' not in c.split(old8)[0][-200:]:
    c = c.replace(old8, new8, 1)
    print("Step 8: step_best_loss init added")
elif 'step_best_loss' in c:
    print("Step 8: step_best_loss already exists")
else:
    print("WARNING: Step 8 - could not find training loop anchor")

# === Step 9: Add per-step best loss saving ===
# After loss_val = loss.item() or similar, add best check
old9 = '            loss_val = loss.item()'
new9 = '''            loss_val = loss.item()

            # Per-step best loss checkpoint
            if loss_val < step_best_loss:
                step_best_loss = loss_val
                _save_checkpoint('best_step', current_loss=step_best_loss)'''
if old9 in c and 'best_step' not in c.split(old9)[0][:500]:
    c = c.replace(old9, new9, 1)
    print("Step 9: per-step best loss saving added")
elif 'best_step' in c:
    print("Step 9: best_step already exists")
else:
    # Try alternative pattern
    alt = None
    for pat in ['loss_val = loss.item()', 'loss_val = loss.detach().item()']:
        if pat in c:
            alt = pat
            break
    if alt:
        print("Step 9: found alternative pattern: %s" % alt)
    else:
        print("WARNING: Step 9 - could not find loss_val assignment")

# === Write result ===
with open(path, 'w') as f:
    f.write(c)

# === Verify syntax ===
import py_compile
try:
    py_compile.compile(path, doraise=True)
    print("\n=== SYNTAX OK - ready to train! ===")
except py_compile.PyCompileError as e:
    print("\nSYNTAX ERROR: %s" % e)

# === Summary ===
for kw in ["_cleanup_checkpoints(", "_full_log_path", "_log(",
           "training_v52_04b_textonly.log", "step_best_loss",
           "best_step", "_save_interval = 60"]:
    cnt = c.count(kw)
    print("  %-40s : %d" % (kw, cnt))

print("\nPATCH_DONE")
