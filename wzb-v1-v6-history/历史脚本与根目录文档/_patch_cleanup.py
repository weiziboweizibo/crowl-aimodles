import subprocess, base64

ssh = r"C:\Windows\System32\OpenSSH\ssh.exe"
server = "REDACTED_USER@REDACTED_GPU_HOST"

# Complete patch: add auto-cleanup + real-time log to training_v52_04b_textonly.log
patch_code = r'''import re

path = "/REDACTED_HOME/minimind-o-master/trainer/train_v52_04b_textonly.py"
f = open(path, "r")
c = f.read()
f.close()

# ====== 1. Add _cleanup_checkpoints function after _save_checkpoint ======
old_func_end = '''    def _save_interrupt_checkpoint():
        """保存中断时的 checkpoint"""
        _save_checkpoint(\'interrupt\')'''

new_with_cleanup = '''    def _save_interrupt_checkpoint():
        """保存中断时的 checkpoint"""
        _save_checkpoint(\'interrupt\')

    def _cleanup_checkpoints(max_keep_newest=10, max_keep_best=10):
        """自动清理checkpoint: 只保留最新的N个和loss最低的N个"""
        import glob, os
        ckpt_files = []
        for fp in glob.glob(os.path.join(save_dir, "*.pt")):
            try:
                sz = os.path.getsize(fp)
                # Skip tiny files (<1MB, likely corrupted/incomplete)
                if sz < 1048576:
                    continue
                # Extract loss from filename or load metadata
                name = os.path.basename(fp)
                # Parse loss from saved checkpoint metadata
                loss_val = float("inf")
                try:
                    ckpt_data = torch.load(fp, map_location="cpu", weights_only=False)
                    loss_val = ckpt_data.get("loss", float("inf"))
                    if isinstance(loss_val, (int, float)):
                        pass
                    else:
                        loss_val = float("inf")
                except Exception:
                    pass
                mtime = os.path.getmtime(fp)
                ckpt_files.append({"path": fp, "name": name, "loss": loss_val,
                                   "mtime": mtime, "size": sz})
            except OSError:
                continue

        if len(ckpt_files) <= max_keep_newest + max_keep_best:
            return 0

        # Sort by mtime desc -> pick newest N
        by_time = sorted(ckpt_files, key=lambda x: x["mtime"], reverse=True)
        keep_newest = set(x["path"] for x in by_time[:max_keep_newest])

        # Sort by loss asc -> pick best N
        by_loss = sorted([x for x in ckpt_files if x["loss"] != float("inf")],
                         key=lambda x: x["loss"])
        keep_best = set(x["path"] for x in by_loss[:max_keep_best])

        keep = keep_newest | keep_best
        deleted = 0
        for item in ckpt_files:
            if item["path"] not in keep:
                try:
                    os.remove(item["path"])
                    deleted += 1
                    msg = "[CLEANUP] Deleted %s (loss=%.4f)" % (item["name"], item["loss"])
                    print(msg, flush=True)
                    loss_log_file.write(msg + "\n")
                except OSError:
                    pass
        return deleted'''

c = c.replace(old_func_end, new_with_cleanup)

# ====== 2. Add cleanup call after each save =====#
old_save_return = "        loss_log_file.write(f\"[SAVE] {tag} => {ckpt_path} {loss_info}\\n\")"
new_save_with_cleanup = """        loss_log_file.write(f"[SAVE] {tag} => {ckpt_path} {loss_info}\\n")
        # Auto-cleanup: keep newest 10 + best 10
        _cleanup_checkpoints(max_keep_newest=10, max_keep_best=10)"""

c = c.replace(old_save_return, new_save_with_cleanup)

# ====== 3. Also write to training_v52_04b_textonly.log (real-time full log) =====#
old_log_open = 'loss_log_path = \'./training_loss.log\''
new_log_open = '''loss_log_path = \'./training_loss.log\'
# 完整实时日志（同时写入 training_v52_04b_textonly.log）
_full_log_path = \'./training_v52_04b_textonly.log\' 
try:
    _full_log_file = open(_full_log_path, \'a\', buffering=1)
except Exception:
    _full_log_file = None'''

c = c.replace(old_log_open, new_log_open)

# ====== 4. Wrap print() to also write to full log file =====#
old_print_start = "    print(f\"\\n{'='*80}\")"
new_print_start = '''    def _log_and_print(msg):
        print(msg, flush=True)
        loss_log_file.write(msg + "\\n")
        if "_full_log_file" in dir() and _full_log_file is not None:
            try:
                _full_log_file.write(msg + "\\n")
            except Exception:
                pass

    _log_and_print(f"\\n{'='*80}")'''

c = c.replace(old_print_start, new_print_start)

# Replace key print calls with _log_and_print (for main progress messages)
# Replace the STARTING TRAINING block prints
c = c.replace('print(" STARTING TRAINING', '_log_and_print(" STARTING TRAINING')
c = c.replace('print("  (按 Ctrl+C', '_log_and_print("  (按 Ctrl+C')
c = c.replace('print(f"\\n[Epoch", '_log_and_print(f"\\n[Epoch')
c = c.replace('print("\\n" + "=" * 80)', '_log_and_print("\\n" + "=" * 80)')
c = c.replace('print(" TRAINING COMPLETE!")', '_log_and_print(" TRAINING COMPLETE!")')

# Write back
f = open(path, "w")
f.write(c)
f.close()

# Verify
checks = ["_cleanup_checkpoints", "max_keep_newest=10", "training_v52_04b_textonly.log", "_log_and_print"]
for ch in checks:
    count = c.count(ch)
    print("  %s: %d occurrences" % (ch, count))
print("PATCH_OK")
'''

encoded = base64.b64encode(patch_code.encode()).decode()
r = subprocess.run([ssh, "-p", "22", server, "echo %s | base64 -d | python3" % encoded],
                   capture_output=True, text=True, timeout=20)
print(r.stdout)
if r.stderr and "Traceback" in r.stderr:
    print("ERROR:", r.stderr[:800])
elif r.stderr:
    print("WARN:", r.stderr[:200])
