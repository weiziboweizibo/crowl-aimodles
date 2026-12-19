import urllib.request, json

BASE = 'http://localhost:8800'

# Test 1: System info
print('=== System Info ===')
r = urllib.request.urlopen(f'{BASE}/api/system/info', timeout=10)
print(json.dumps(json.loads(r.read().decode()), indent=2))

# Test 2: Model status
print('\n=== Model Status ===')
r = urllib.request.urlopen(f'{BASE}/api/model/status', timeout=10)
print(json.loads(r.read().decode()))

# Test 3: Checkpoints list
print('\n=== Checkpoints ===')
r = urllib.request.urlopen(f'{BASE}/api/checkpoints', timeout=10)
data = json.loads(r.read().decode())
for c in data.get('checkpoints', []):
    print(f"  {c['name']} ({c['size_mb']}MB) - {c['modified'][:19]}")
if not data.get('checkpoints'):
    print('  (none yet - still downloading)')
