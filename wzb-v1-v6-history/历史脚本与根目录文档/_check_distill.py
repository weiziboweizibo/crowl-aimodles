import ast
files = ['trainer/distill_generator.py', 'trainer/train_v52_1b_distill.py', 'launch_distill.py']
for f in files:
    ast.parse(open(f).read())
    print('OK:', f)
print('ALL SYNTAX OK')
