import re

path = '/REDACTED_HOME/minimind-o-master/trainer/train_v52_04b_textonly.py'
with open(path, 'r') as f:
    c = f.read()

# Fix: _log(f("...")) -> _log("...")
c = c.replace('_log(f("\\n" + "=" * 80))', '_log("\\n" + "=" * 80)')

with open(path, 'w') as f:
    f.write(c)

import py_compile
try:
    py_compile.compile(path, doraise=True)
    print("SYNTAX OK")
except py_compile.PyCompileError as e:
    print("ERROR: %s" % e)
