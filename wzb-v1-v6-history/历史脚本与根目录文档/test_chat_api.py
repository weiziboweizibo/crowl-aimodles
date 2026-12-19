import requests, json

# Test 1: Model status
print("=== Test: /api/model/status ===")
r = requests.get('http://localhost:8800/api/model/status')
print(r.status_code, r.text[:200])

# Test 2: List checkpoints
print("\n=== Test: /api/server/list-checkpoints ===")
r = requests.post('http://localhost:8800/api/server/list-checkpoints',
    json={'host': 'REDACTED_GPU_HOST', 'port': 22, 'user': 'REDACTED_USER'})
print(r.status_code, r.text[:500])
