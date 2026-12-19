path = '/REDACTED_HOME/minimind-o-master/trainer/train_v52_04b_textonly.py'
with open(path, 'r') as f:
    c = f.read()

# Find and fix the broken _full_log_file section
# Current broken state has: open() then immediately _full_log_file = None
# Fix: remove the None assignment that's outside except

old_bad = '''_full_log_file = open(_full_log_path, 'a', buffering=1)
        _full_log_file = None'''

new_good = '''_full_log_file = open(_full_log_path, 'a', buffering=1)
    except Exception:
        _full_log_file = None'''

if old_bad in c:
    c = c.replace(old_bad, new_good)
    print("Fixed _full_log_file try/except")
else:
    print("Pattern not found, trying alt...")
    # Show context
    idx = c.find('_full_log_path')
    if idx >= 0:
        print("Context:", repr(c[idx:idx+200]))

with open(path, 'w') as f:
    f.write(c)

import py_compile
try:
    py_compile.compile(path, doraise=True)
    print("SYNTAX OK")
except py_compile.PyCompileError as e:
    print("ERROR: %s" % e)
