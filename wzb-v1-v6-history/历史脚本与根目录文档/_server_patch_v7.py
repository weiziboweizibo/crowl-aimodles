import os, re, glob as _glob

path = '/REDACTED_HOME/minimind-o-master/trainer/train_v52_04b_textonly.py'
bak = path + '.bak'

os.system('cp %s %s' % (bak, path))
with open(path, 'r') as f:
    c = f.read()
print("Restored (%d bytes)" % len(c))
changes = 0

# Step 2: save_interval 1800 -> 60
c = c.replace('_save_interval = 1800', '_save_interval = 60')
print("Step 2: OK"); changes += 1

# Step 3: cleanup via regex
pat3 = r'(    def _save_interrupt_checkpoint\(\):\s+""".*?""")'
cb = []
cb.append('    def _cleanup_checkpoints(max_keep_newest=10, max_keep_best=10):')
cb.append('        """Auto cleanup"""')
cb.append('        ckpt_files = []')
cb.append('        for fp in _glob.glob(os.path.join(save_dir, "*.pt")):')
cb.append('            try:')
cb.append('                sz = os.path.getsize(fp)')
cb.append('                if sz < 1048576: continue')
cb.append('                name = os.path.basename(fp)')
cb.append('                loss_val = float("inf")')
cb.append('                try:')
cb.append('                    cd = torch.load(fp, map_location="cpu", weights_only=False)')
cb.append('                    lv = cd.get("loss", float("inf"))')
cb.append('                    if isinstance(lv, (int, float)): loss_val = float(lv)')
cb.append('                except Exception: pass')
cb.append('                mtime = os.path.getmtime(fp)')
cb.append('                ckpt_files.append({"path":fp,"name":name,"loss":loss_val,"mtime":mtime})')
cb.append('            except OSError: continue')
cb.append('        total = len(ckpt_files)')
cb.append('        if total <= max_keep_newest + max_keep_best: return 0')
cb.append('        by_time = sorted(ckpt_files, key=lambda x:x["mtime"], reverse=True)')
cb.append('        keep_newest = set(x["path"] for x in by_time[:max_keep_newest])')
cb.append('        valid = [x for x in ckpt_files if x["loss"] != float("inf")]')
cb.append('        by_loss = sorted(valid, key=lambda x: x["loss"])')
cb.append('        keep_best = set(x["path"] for x in by_loss[:max_keep_best])')
cb.append('        keep = keep_newest | keep_best')
cb.append('        deleted = 0')
cb.append('        for item in ckpt_files:')
cb.append('            if item["path"] not in keep:')
cb.append('                try:')
cb.append('                    os.remove(item["path"]); deleted += 1')
cb.append('                    msg = "[CLEANUP] Deleted %s (%.4f) [%d]" % (item["name"], item["loss"], len(keep))')
cb.append('                    print(msg, flush=True)')
cb.append('                    print(msg, file=loss_log_file, flush=True)')
cb.append('                except OSError: pass')
cb.append('        return deleted')
new3 = '\n'.join(cb) + '\n\\1'
c3, n3 = re.subn(pat3, new3, c)
if n3 > 0: c = c3; print("Step 3: OK"); changes += 1

# Step 4: cleanup call after [SAVE]
idx = c.find('[SAVE]')
if idx >= 0:
    le = c.find('\n', idx); sl = c[idx:le]
    if '_cleanup_checkpoints' not in sl:
        c = c.replace(sl, sl + '\n        _cleanup_checkpoints()')
        print("Step 4: OK"); changes += 1

# Step 5: full log path (ALL lines must have 4-space indent!)
old5 = "loss_log_path = './training_loss.log'"
new5 = ("loss_log_path = './training_loss.log'\n"
        "    _full_log_path = './training_v52_04b_textonly.log'\n"
        "    try:\n        _full_log_file = open(_full_log_path, 'a', buffering=1)\n"
        "    except Exception:\n        _full_log_file = None")
c = c.replace(old5, new5)
print("Step 5: OK"); changes += 1

# Step 6: _log helper (use regex to match full line including any unicode chars)
pat6 = r'(print\(f"\\n\{[\'\"].{1,10}\}80"\)\)\n    print\(" STARTING TRAINING[^"]*\")'
ll = []
ll.append('def _log(msg):')
ll.append('    print(msg, flush=True)')
ll.append('    print(msg, file=loss_log_file, flush=True)')
ll.append('    if "_full_log_file" in dir() and _full_log_file is not None:')
ll.append('        try:')
ll.append('            print(msg, file=_full_log_file, flush=True)')
ll.append('        except Exception:')
ll.append('            pass')
ll.append('_log(f("\\n" + "=" * 80))')
ll.append('_log(" STARTING TRAINING")')
new6 = '\n'.join(ll)
c6, n6 = re.subn(pat6, new6, c)
if n6 > 0:
    c = c6
    print("Step 6: OK"); changes += 1
else:
    print("Step 6: WARN - no match")

# Step 7: print -> _log
for s, r in [('print(" STARTING TRAINING', '_log(" STARTING TRAINING'),
             ('print("  (', '_log("  ('),
             ('print(f"\\n[Epoch', '_log(f"\\n[Epoch'),
             ('print(" TRAINING COMPLETE")', '_log(" TRAINING COMPLETE")')]:
    if s in c: c = c.replace(s, r)
print("Step 7: OK"); changes += 1

# Step 8: step_best_loss init
old8 = '    for epoch in range(args.epochs):'
if old8 in c and 'step_best_loss' not in c.split(old8)[0][-100:]:
    c = c.replace(old8, "    step_best_loss = float('inf')\n\n" + old8, 1)
    print("Step 8: OK"); changes += 1

# Step 9: per-step best saving
old9 = "                })\n\n                if global_step > 0"
if old9 in c and 'best_step' not in c:
    new9 = ("                })"
            "\n\n                if loss_val < step_best_loss:"
            "\n                    step_best_loss = loss_val"
            "\n                    _save_checkpoint('best_step', current_loss=step_best_loss)"
            "\n\n                if global_step > 0")
    c = c.replace(old9, new9, 1)
    print("Step 9: OK"); changes += 1

with open(path, 'w') as f:
    f.write(c)

import py_compile
try:
    py_compile.compile(path, doraise=True)
    print("\n=== SYNTAX OK === (%d changes)" % changes)
except py_compile.PyCompileError as e:
    print("\nSYNTAX ERROR: %s" % e)

for kw in ["_cleanup_checkpoints(", "_full_log_path", "_log(",
           "training_v52_04b_textonly.log", "step_best_loss",
           "best_step", "_save_interval = 60"]:
    print("  %-45s : %d" % (kw, c.count(kw)))
print("DONE")
