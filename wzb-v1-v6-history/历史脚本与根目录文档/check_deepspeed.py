#!/usr/bin/env python3
import sys
try:
    import deepspeed
    print(f"DeepSpeed version: {deepspeed.__version__}")
    print("Installation: OK")
except ImportError:
    print("DeepSpeed not installed")
    sys.exit(1)
