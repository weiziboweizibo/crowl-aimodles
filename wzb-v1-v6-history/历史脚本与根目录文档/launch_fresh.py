#!/usr/bin/env python3
"""强制重新加载 3B 模型并训练"""
import sys
import os
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

# 清除所有已导入的模块缓存
modules_to_remove = [k for k in sys.modules.keys() if 'model_v52_3b' in k or 'train_v52_3b' in k]
for m in modules_to_remove:
    del sys.modules[m]

# 强制清除文件系统缓存
import subprocess
subprocess.run(['find', '/REDACTED_HOME/minimind-o-master', '-name', '__pycache__', '-exec', 'rm', '-rf', '{}', '+'], 
               capture_output=True)

print("✅ Cache cleared, starting fresh training...")
sys.path.insert(0, '/REDACTED_HOME/minimind-o-master')

# Now import and run
from trainer.train_v52_3b import main
main()
