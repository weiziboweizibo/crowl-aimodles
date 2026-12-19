path = '/REDACTED_HOME/minimind-o-master/trainer/train_v52_04b_textonly.py'
with open(path, 'r') as f:
    c = f.read()

# Fix: replace the loss_log_file line with a guarded version
old = 'print(msg, file=loss_log_file, flush=True)'
new = 'if "loss_log_file" in dir(): print(msg, file=loss_log_file, flush=True)'

if old in c:
    c = c.replace(old, new, 1)  # only replace first occurrence (inside _log)
    print("Fixed")
else:
    print("NOT FOUND")

with open(path, 'w') as f:
    f.write(c)

import py_compile
try:
    py_compile.compile(path, doraise=True)
    print("SYNTAX OK")
except py_compile.PyCompileError as e:
    print("ERROR: %s" % e)
