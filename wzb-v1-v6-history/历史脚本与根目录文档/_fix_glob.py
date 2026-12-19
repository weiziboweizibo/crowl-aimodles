path = '/REDACTED_HOME/minimind-o-master/trainer/train_v52_04b_textonly.py'
with open(path, 'r') as f:
    c = f.read()

# Fix _glob -> glob in _cleanup_checkpoints
c = c.replace('_glob.glob(', 'glob.glob(')

with open(path, 'w') as f:
    f.write(c)

# Also add import glob if not present
if 'import glob' not in c:
    # Add after existing imports (find the last import line)
    idx = c.rfind('\nimport ')
    if idx >= 0:
        eol = c.find('\n', idx + 1)
        c = c[:eol] + '\nimport glob\n' + c[eol+1:]
        with open(path, 'w') as f:
            f.write(c)

import py_compile
try:
    py_compile.compile(path, doraise=True)
    print("SYNTAX OK - fixed")
except py_compile.PyCompileError as e:
    print("ERROR: %s" % e)
