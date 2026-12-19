import urllib.request, json

BASE = 'http://localhost:8800'

# Check current status
r = urllib.request.urlopen(f'{BASE}/api/model/status', timeout=10)
data = json.loads(r.read().decode())
print(f'is_loaded: {data["is_loaded"]}')
print(f'device: {data.get("device")}')
print(f'ckpt_info: {data.get("ckpt_info")}')
print(f'gpu: {data.get("gpu")}')
