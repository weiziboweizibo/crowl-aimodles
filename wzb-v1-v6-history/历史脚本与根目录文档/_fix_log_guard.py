import re

path = '/REDACTED_HOME/minimind-o-master/trainer/train_v52_04b_textonly.py'
with open(path, 'r') as f:
    c = f.read()

# Fix _log: guard loss_log_file access same as _full_log_file
old = '''    print(msg, file=loss_log_file, flush=True)
    if "_full_log_file" in dir()'''
new = '''    if "loss_log_file" in dir():
        print(msg, file=loss_log_file, flush=True)
    if "_full_log_file" in dir()'''

if old in c:
    c = c.replace(old, new)
    print("Fixed _log loss_log_file guard")
else:
    print("Pattern not found, showing context:")
    idx = c.find('def _log')
    if idx >= 0:
        print(c[idx:idx+300])

with open(path, 'w') as f:
    f.write(c)

import py_compile
try:
    py_compile.compile(path, doraise=True)
    print("SYNTAX OK")
except py_compile.PyCompileError as e:
    print("ERROR: %s" % e)
