import base64
import sys

with open(r'c:\Users\REDACTED_USER\Desktop\WZB-MODLE\minimind-o-master\model\model_v52_3b.py', 'rb') as f:
    data = f.read()

b64 = base64.b64encode(data).decode('ascii')
print(f"SIZE:{len(b64)}")
print(b64)
