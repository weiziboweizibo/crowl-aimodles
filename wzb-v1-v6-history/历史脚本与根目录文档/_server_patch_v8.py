import os, re, glob as _glob

path = '/REDACTED_HOME/minimind-o-master/trainer/train_v52_04b_textonly.py'
bak = path + '.bak'
os.system('cp %s %s' % (bak, path))
with open(path, 'r') as f:
    lines = f.readlines()
print("Restored (%d lines)" % len(lines))

changes = 0

# Helper: find line index by content (partial match)
def find_line(partial, start=0):
    for i in range(start, len(lines)):
        if partial in lines[i]:
            return i
    return -1

# Step 2: save_interval
for i, l in enumerate(lines):
    if '_save_interval = 1800' in l:
        lines[i] = l.replace('_save_interval = 1800', '_save_interval = 60')
        print("Step 2: L%d" % (i+1)); changes += 1; break

# Step 3: Insert _cleanup_checkpoints before _save_interrupt_checkpoint
idx = find_line('def _save_interrupt_checkpoint')
if idx >= 0:
    cb = [
        '    def _cleanup_checkpoints(max_keep_newest=10, max_keep_best=10):\n',
        '        """Auto cleanup: keep newest N + best loss N checkpoints"""\n',
        '        ckpt_files = []\n',
        '        for fp in _glob.glob(os.path.join(save_dir, "*.pt")):\n',
        '            try:\n',
        '                sz = os.path.getsize(fp)\n',
        '                if sz < 1048576: continue\n',
        '                name = os.path.basename(fp)\n',
        '                loss_val = float("inf")\n',
        '                try:\n',
        '                    cd = torch.load(fp, map_location="cpu", weights_only=False)\n',
        '                    lv = cd.get("loss", float("inf"))\n',
        '                    if isinstance(lv, (int, float)): loss_val = float(lv)\n',
        '                except Exception: pass\n',
        '                mtime = os.path.getmtime(fp)\n',
        '                ckpt_files.append({"path":fp,"name":name,"loss":loss_val,"mtime":mtime})\n',
        '            except OSError: continue\n',
        '        total = len(ckpt_files)\n',
        '        if total <= max_keep_newest + max_keep_best: return 0\n',
        '        by_time = sorted(ckpt_files, key=lambda x:x["mtime"], reverse=True)\n',
        '        keep_newest = set(x["path"] for x in by_time[:max_keep_newest])\n',
        '        valid = [x for x in ckpt_files if x["loss"] != float("inf")]\n',
        '        by_loss = sorted(valid, key=lambda x: x["loss"])\n',
        '        keep_best = set(x["path"] for x in by_loss[:max_keep_best])\n',
        '        keep = keep_newest | keep_best\n',
        '        deleted = 0\n',
        '        for item in ckpt_files:\n',
        '            if item["path"] not in keep:\n',
        '                try:\n',
        '                    os.remove(item["path"]); deleted += 1\n',
        '                    msg = "[CLEANUP] Deleted %s (%.4f) [%d]" % (item["name"], item["loss"], len(keep))\n',
        '                    print(msg, flush=True)\n',
        '                    print(msg, file=loss_log_file, flush=True)\n',
        '                except OSError: pass\n',
        '        return deleted\n',
        '\n',
    ]
    for j, cl in enumerate(cb):
        lines.insert(idx + j, cl)
    print("Step 3: before L%d (+%d lines)" % (idx+1, len(cb))); changes += 1

# Step 4: cleanup call after [SAVE]
idx = find_line('[SAVE]')
if idx >= 0:
    # Use the same indent as the [SAVE] line
    eol = lines[idx].rstrip('\n')
    n_leading = len(eol) - len(eol.lstrip())
    indent = ' ' * n_leading
    lines[idx] = eol + '\n' + indent + '_cleanup_checkpoints()\n'
    print("Step 4: L%d (indent=%d)" % (idx+1, n_leading)); changes += 1

# Step 5: full log path after loss_log_path
idx = find_line("loss_log_path = './training_loss.log'")
if idx >= 0:
    base = ' ' * (len(lines[idx]) - len(lines[idx].lstrip()))
    extra = [
        base + "_full_log_path = './training_v52_04b_textonly.log'\n",
        base + "try:\n",
        base + "    _full_log_file = open(_full_log_path, 'a', buffering=1)\n",
        base + "except Exception:\n",
        base + "    _full_log_file = None\n",
    ]
    for j, el in enumerate(extra):
        lines.insert(idx + 1 + j, el)
    print("Step 5: after L%d (+%d lines)" % (idx+1, len(extra))); changes += 1

# Step 6: Replace separator print + STARTING TRAINING print with _log def + calls
idx = find_line("print(f\"\\n{'='*80}\")")
if idx < 0:
    idx = find_line('=' * 80)
if idx >= 0:
    # Check next line has STARTING TRAINING
    next_idx = idx + 1
    if next_idx < len(lines) and 'STARTING TRAINING' in lines[next_idx]:
        # Replace both lines with _log def + calls
        # Get indent from the line we're replacing (should be 4 for main-level)
        base_indent = '    '
        log_code = [
            base_indent + "def _log(msg):\n",
            base_indent + "    print(msg, flush=True)\n",
            base_indent + "    print(msg, file=loss_log_file, flush=True)\n",
            base_indent + "    if \"_full_log_file\" in dir() and _full_log_file is not None:\n",
            base_indent + "        try:\n",
            base_indent + "            print(msg, file=_full_log_file, flush=True)\n",
            base_indent + "        except Exception:\n",
            base_indent + "            pass\n",
            base_indent + "_log(f(\"\\n\" + \"=\" * 80))\n",
            base_indent + "_log(\" STARTING TRAINING\")\n",
        ]
        # Remove old 2 lines, insert new
        lines[idx:next_idx+1] = log_code
        print("Step 6: L%d-L%d replaced" % (idx+1, next_idx+1)); changes += 1

# Step 7: print -> _log for remaining key prints
replacements = [
    ('print(" STARTING TRAINING', '_log(" STARTING TRAINING'),
    ('print("  (', '_log("  ('),
    ('print(f"\\n[Epoch', '_log(f"\\n[Epoch'),
    ('print(" TRAINING COMPLETE")', '_log(" TRAINING COMPLETE")'),
]
count7 = 0
for i, l in enumerate(lines):
    for old_s, new_s in replacements:
        if old_s in l:
            lines[i] = l.replace(old_s, new_s, 1)
            count7 += 1
            break
print("Step 7: %d replacements" % count7); changes += 1

# Step 8: step_best_loss init before training loop
idx = find_line('for epoch in range(args.epochs)')
if idx >= 0 and 'step_best_loss' not in ''.join(lines[max(0,idx-5):idx]):
    lines.insert(idx, "    step_best_loss = float('inf')\n\n")
    print("Step 8: before L%d" % (idx+1)); changes += 1

# Step 9: per-step best saving after pbar.set_postfix
idx = find_line("})")
# Find the one after pbar.set_postfix by checking context
search_start = 0
while True:
    idx = find_line("})", search_start)
    if idx < 0: break
    # Check if this is pbar.set_postfix by looking nearby
    context = ''.join(lines[max(0,idx-3):idx+2])
    if 'pbar' in context or 'postfix' in context or ('lr' in context and 'loss' in context):
        # Next non-empty line should be "if global_step > 0"
        ni = idx + 1
        while ni < len(lines) and lines[ni].strip() == '':
            ni += 1
        if ni < len(lines) and 'global_step > 0' in lines[ni]:
            insert_code = [
                "\n",
                "                if loss_val < step_best_loss:\n",
                "                    step_best_loss = loss_val\n",
                "                    _save_checkpoint('best_step', current_loss=step_best_loss)\n",
                "\n",
            ]
            for j, ic in enumerate(insert_code):
                lines.insert(ni + j, ic)
            print("Step 9: after pbar L%d" % (idx+1)); changes += 1
            break
    search_start = idx + 1

# Write result
with open(path, 'w') as f:
    f.writelines(lines)

import py_compile
try:
    py_compile.compile(path, doraise=True)
    print("\n=== SYNTAX OK === (%d changes)" % changes)
except py_compile.PyCompileError as e:
    print("\nSYNTAX ERROR: %s" % e)

# Summary
with open(path, 'r') as f:
    fc = f.read()
for kw in ["_cleanup_checkpoints(", "_full_log_path", "_log(",
           "training_v52_04b_textonly.log", "step_best_loss",
           "best_step", "_save_interval = 60"]:
    print("  %-45s : %d" % (kw, fc.count(kw)))
print("DONE")
