import re

path = '/REDACTED_HOME/minimind-o-master/trainer/train_v52_04b_textonly.py'
with open(path, 'r') as f:
    c = f.read()

# Fix _log indent: def _log at 0 space -> should be 4 spaces
# Also fix its body: each line needs +4 more spaces
c = c.replace('\ndef _log(msg):', '\n    def _log(msg):')
# Fix body indent (currently 4 spaces, needs 8; currently 8 needs 12)
c = c.replace('    print(msg, flush=True)\n    print(msg, file=loss_log_file, flush=True)',
               '        print(msg, flush=True)\n        print(msg, file=loss_log_file, flush=True)')
c = c.replace('    if "_full_log_file" in dir()',
               '        if "_full_log_file" in dir()')
c = c.replace('        try:',
               '            try:')
c = c.replace('            print(msg, file=_full_log_file, flush=True)',
               '                print(msg, file=_full_log_file, flush=True)')
c = c.replace('        except Exception:',
               '            except Exception:')
c = c.replace('            pass',
               '                pass')

with open(path, 'w') as f:
    f.write(c)

import py_compile
try:
    py_compile.compile(path, doraise=True)
    print("SYNTAX OK")
except py_compile.PyCompileError as e:
    print("SYNTAX ERROR: %s" % e)

# Show the fixed area
idx = c.find('def _log')
if idx >= 0:
    print("Context:")
    print(c[idx:idx+300])
