import py_compile
try:
    py_compile.compile('/REDACTED_HOME/minimind-o-master/trainer/train_v52_04b_textonly.py.bak', doraise=True)
    print('BAK SYNTAX OK')
except py_compile.PyCompileError as e:
    print('BAK SYNTAX ERROR: %s' % e)
