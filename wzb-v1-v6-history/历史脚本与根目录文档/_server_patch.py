import re, os, glob as _glob

path = "/REDACTED_HOME/minimind-o-master/trainer/train_v52_04b_textonly.py"
f = open(path); c = f.read(); f.close()

# === 1. Add _cleanup_checkpoints after _save_interrupt_checkpoint ===
old1 = '    def _save_interrupt_checkpoint():\n        """'
new1 = '''    def _save_interrupt_checkpoint():
        """Save checkpoint on interrupt"""
        _save_checkpoint('interrupt')

    def _cleanup_checkpoints(max_keep_newest=10, max_keep_best=10):
        """Auto cleanup: keep newest N + best loss N checkpoints"""
        ckpt_files = []
        for fp in _glob.glob(os.path.join(save_dir, "*.pt")):
            try:
                sz = os.path.getsize(fp)
                if sz < 1048576:  # skip tiny files (<1MB)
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

        # Keep newest N
        by_time = sorted(ckpt_files, key=lambda x: x["mtime"], reverse=True)
        keep_newest = set(x["path"] for x in by_time[:max_keep_newest])

        # Keep best N (lowest loss)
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
                    loss_log_file.write(msg + "\n")
                except OSError:
                    pass
        return deleted'''

c = c.replace(old1, new1)

# === 2. Add cleanup call after each save ===
old2 = 'loss_log_file.write(f"[SAVE] {tag} => {ckpt_path} {loss_info}\\n")'
# Find what's actually there
idx = c.find('[SAVE]')
if idx >= 0:
    # Find end of this line
    line_end = c.find('\n', idx)
    save_line = c[idx:line_end]
    c = c.replace(save_line,
                   save_line + '\n        _cleanup_checkpoints()')

# === 3. Add full log file (training_v52_04b_textonly.log) ===
old3 = "loss_log_path = './training_loss.log'"
new3 = '''loss_log_path = './training_loss.log'
_full_log_path = './training_v52_04b_textonly.log'
try:
    _full_log_file = open(_full_log_path, 'a', buffering=1)
except Exception:
    _full_log_file = None'''
c = c.replace(old3, new3)

# === 4. Add _log helper that writes to both logs ===
old4 = None
for candidate in ["print(f\"\\n\" + \"=\" * 80)", "print(f\"\\n{chr(61)*80}\")",
                   "print(f\"\\n\", \"=\" * 80)"]:
    if candidate in c:
        old4 = candidate
        break
if not old4:
    idx = c.find('print(f"\\n')
    if idx >= 0:
        end = c.find('")', idx)
        if end >= 0:
            old4 = c[idx:end+2]
if not old4:
    print("WARNING: Could not find separator print, skipping _log wrapper")
    old4 = "NEVER_MATCH_THIS_STRING_XYZ"

new4 = '''def _log(msg):
    print(msg, flush=True)
    loss_log_file.write(msg + "\\n")
    if "_full_log_file" in dir() and _full_log_file is not None:
        try:
            _full_log_file.write(msg + "\\n")
        except Exception:
            pass
_log(f"\\n""" + "=" * 80 + """")'''
if old4 != "NEVER_MATCH_THIS_STRING_XYZ":
    c = c.replace(old4, new4)

# Replace key prints with _log
replacements = [
    ('print(" STARTING TRAINING', '_log(" STARTING TRAINING'),
    ('print("  (', '_log("  ('),
    ('print(f"\\n[Epoch', '_log(f"\\n[Epoch'),
    ('print(" TRAINING COMPLETE")', '_log(" TRAINING COMPLETE")'),
]
for old_s, new_s in replacements:
    c = c.replace(old_s, new_s)

f = open(path, "w")
f.write(c)
f.close()

# Verify
for kw in ["_cleanup_checkpoints", "_full_log_path", "_log(", 
           "training_v52_04b_textonly.log"]:
    cnt = c.count(kw)
    print("  %s : %d" % (kw, cnt))
print("PATCH_DONE")
