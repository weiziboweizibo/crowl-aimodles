import re

path = '/REDACTED_HOME/minimind-o-master/trainer/train_v52_04b_textonly.py'
with open(path, 'r') as f:
    c = f.read()

# Insert _log def before first _log( call
log_def = '''def _log(msg):
    print(msg, flush=True)
    print(msg, file=loss_log_file, flush=True)
    if "_full_log_file" in dir() and _full_log_file is not None:
        try:
            print(msg, file=_full_log_file, flush=True)
        except Exception:
            pass
'''

idx = c.find('    _log(')
if idx >= 0:
    c = c[:idx] + log_def + '\n' + c[idx:]
    with open(path, 'w') as f:
        f.write(c)
    print("_log def inserted before first _log() call")
else:
    print("No _log() call found")

import py_compile
try:
    py_compile.compile(path, doraise=True)
    print("SYNTAX OK")
except py_compile.PyCompileError as e:
    print("SYNTAX ERROR: %s" % e)
