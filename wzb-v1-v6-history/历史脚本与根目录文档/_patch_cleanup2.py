import subprocess, base64

ssh = r"C:\Windows\System32\OpenSSH\ssh.exe"
server = "REDACTED_USER@REDACTED_GPU_HOST"

# Write patch as file on server, then run it
patch = """import re
path = "/REDACTED_HOME/minimind-o-master/trainer/train_v52_04b_textonly.py"
f = open(path); c = f.read(); f.close()

# 1. Add _cleanup_checkpoints function after _save_interrupt_checkpoint
old1 = '    def _save_interrupt_checkpoint():\\n        """\\u4fdd\\u5b58\\u4e2d\\u65ad\\u65f6\\u7684 checkpoint"""\\n        _save_checkpoint(\\'interrupt\\')'
new1 = '''    def _save_interrupt_checkpoint():
        """保存中断时的 checkpoint"""
        _save_checkpoint('interrupt')

    def _cleanup_checkpoints(max_keep_newest=10, max_keep_best=10):
        """自动清理checkpoint: 只保留最新的N个和loss最低的N个"""
        import glob as _glob
        _ckpt_files = []
        for _fp in _glob.glob(__import__('os').path.join(save_dir, "*.pt")):
            try:
                _sz = __import__('os').path.getsize(_fp)
                if _sz < 1048576: continue
                _name = __import__('os').path.basename(_fp)
                _loss_val = float("inf")
                try:
                    _cd = torch.load(_fp, map_location="cpu", weights_only=False)
                    _lv = _cd.get("loss", float("inf"))
                    if isinstance(_lv, (int, float)): _loss_val = float(_lv)
                except Exception: pass
                _mtime = __import__('os').path.getmtime(_fp)
                _ckpt_files.append({"path":_fp,"name":_name,"loss":_loss_val,"mtime":_mtime})
            except OSError: continue
        if len(_ckpt_files) <= max_keep_newest + max_keep_best: return 0
        _by_time = sorted(_ckpt_files, key=lambda x:x["mtime"], reverse=True)
        _keep_n = set(x["path"] for x in _by_time[:max_keep_newest])
        _by_loss = sorted([x for x in _ckpt_files if x["loss"]!=float("inf")], key=lambda x:x["loss"])
        _keep_b = set(x["path"] for x in _by_loss[:max_keep_best])
        _keep = _keep_n | _keep_b
        _deleted = 0
        for _item in _ckpt_files:
            if _item["path"] not in _keep:
                try:
                    __import__('os').remove(_item["path"])
                    _deleted += 1
                    _msg = "[CLEANUP] Deleted %s (loss=%.4f)" % (_item["name"], _item["loss"])
                    print(_msg, flush=True)
                    loss_log_file.write(_msg + "\\n")
                except OSError: pass
        return _deleted'''

c = c.replace(old1, new1)

# 2. Add cleanup call after each save
old2 = 'loss_log_file.write(f"[SAVE] {tag} => {ckpt_path} {loss_info}\\n")'
if old2 not in c:
    # Try alternate form
    old2 = "loss_log_file.write(f'[SAVE] {tag}"
c2 = 'loss_log_file.write(f"[SAVE] {tag} => {ckpt_path} {loss_info}\\n")\\n        # Auto-cleanup\\n        _cleanup_checkpoints(max_keep_newest=10, max_keep_best=10)'
c = c.replace(old2, c2) if old2 in c else c

# 3. Add full log file
old3 = 'loss_log_path = ./training_loss.log'
new3 = '''loss_log_path = './training_loss.log'
_full_log_path = './training_v52_04b_textonly.log'
try:
    _full_log_file = open(_full_log_path, 'a', buffering=1)
except Exception:
    _full_log_file = None'''
c = c.replace(old3, new3)

# 4. Add _log_and_print helper and replace key prints
old4 = 'print(f"\\n{chr(61)*80}")'
new4 = '''def _log(msg):
    print(msg, flush=True)
    loss_log_file.write(msg + chr(10))
    if '_full_log_file' in dir() and _full_log_file is not None:
        try: _full_log_file.write(msg + chr(10))
        except Exception: pass
_log(f"\\n""" + chr(61)*80 + """")'''
c = c.replace(old4, new4)

# Replace remaining key prints with _log
for target in ['print(" STARTING TRAINING', 'print("  (', 'print(f"\\n[Epoch',
               'print("\\n" + "="', 'print(" TRAINING COMPLETE')']:
    if target in c:
        c = c.replace(target, '_log(' + target[6:])

f = open(path, "w")
f.write(c)
f.close()
for kw in ["_cleanup_checkpoints", "_full_log_path", "_log(", "training_v52_04b"]:
    cnt = c.count(kw)
    print("  %s: %d" % (kw, cnt))
print("DONE")
"""

encoded = base64.b64encode(patch.encode('utf-8')).decode()
cmd = "echo '%s' | base64 -d > /tmp/patch_train.py && python3 /tmp/patch_train.py" % encoded
r = subprocess.run([ssh, "-p", "22", server, cmd],
                   capture_output=True, text=True, timeout=20)
print(r.stdout)
if r.stderr and "Traceback" in r.stderr:
    print("ERR:", r.stderr[:1000])
elif r.stderr:
    print("WARN:", r.stderr[:300])
