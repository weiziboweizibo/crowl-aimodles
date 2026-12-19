import base64, sys

b64_file = '/tmp/model_gc_b64.txt'
out_file = '/REDACTED_HOME/minimind-o-master/model/model_v52_3b.py'

with open(b64_file, 'r') as f:
    b64 = f.read().strip()

data = base64.b64decode(b64)
with open(out_file, 'wb') as f:
    f.write(data)

print(f'OK - Written {len(data)} bytes to {out_file}')
