#!/usr/bin/env python3
import json

config_path = 'DATA_ROOT/minimind-o/minimind-o-master/trainer/ds_config_zero_offload.json'

try:
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    print("=" * 60)
    print("✅ JSON配置文件验证通过!")
    print("=" * 60)
    print(f"ZeRO Stage: {config['zero_optimization']['stage']}")
    print(f"Offload Optimizer: {config['zero_optimization']['offload_optimizer']['device']}")
    print(f"BF16 Enabled: {config['bf16']['enabled']}")
    print("=" * 60)
    
except json.JSONDecodeError as e:
    print(f"❌ JSON格式错误: {e}")
    exit(1)
except Exception as e:
    print(f"❌ 错误: {e}")
    exit(1)
