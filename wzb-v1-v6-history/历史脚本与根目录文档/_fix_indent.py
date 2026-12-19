import os, re

path = '/REDACTED_HOME/minimind-o-master/trainer/train_v52_04b_textonly.py'
with open(path, 'r') as f:
    c = f.read()

# Find and replace the broken _log function block
# The broken block starts with "def _log(msg):" at 4-space indent
# and ends before "if torch.cuda.is_available():" (which should be at 4-space)

old_block = '''    def _log(msg):
        print(msg, flush=True)
        loss_log_file.write(msg + "\\n")
        if "_full_log_file" in dir() and _full_log_file is not None:
            try:
                _full_log_file.write(msg + "\\n")
            except Exception:
                pass
_log(f"\\n""" + "=" * 80 + """")'''

new_block = '''    def _log(msg):
        print(msg, flush=True)
        loss_log_file.write(msg + "\\n")
        if "_full_log_file" in dir() and _full_log_file is not None:
            try:
                _full_log_file.write(msg + "\\n")
            except Exception:
                pass
    _log(f("\\n" + "=" * 80))'''

if old_block in c:
    c = c.replace(old_block, new_block)
    print("Replaced via exact match - METHOD 1")
else:
    # Try method 2: regex-based replacement
    pattern = r'    def _log\(msg\):.*?(?=\n    if torch\.cuda\.is_available)'
    replacement = '''    def _log(msg):
        print(msg, flush=True)
        loss_log_file.write(msg + "\\n")
        if "_full_log_file" in dir() and _full_log_file is not None:
            try:
                _full_log_file.write(msg + "\\n")
            except Exception:
                pass
    _log(f("\\n" + "=" * 80))
    '''
    new_c, n = re.subn(pattern, replacement, c, flags=re.DOTALL)
    if n > 0:
        c = new_c
        print("Replaced via regex - METHOD 2 (%d matches)" % n)
    else:
        print("ERROR: Could not find _log block to replace!")
        # Debug: show what's around def _log
        idx = c.find('def _log')
        if idx >= 0:
            print("Context around _log:")
            print(repr(c[idx-20:idx+300]))
        exit(1)

with open(path, 'w') as f:
    f.write(c)

import py_compile
try:
    py_compile.compile(path, doraise=True)
    print("SYNTAX OK - ready to train!")
except py_compile.PyCompileError as e:
    print("SYNTAX ERROR: %s" % e)
    # Show the problematic area
    with open(path) as f:
        lines = f.readlines()
    for i in range(488, 510):
        if i < len(lines):
            print("  L%d|%s" % (i+1, repr(lines[i].rstrip())))
