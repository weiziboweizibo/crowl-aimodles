import requests

url = 'http://REDACTED_REMOTE_HOST:5000/api/training/start'

# Test A2A full parameter training
print("Testing a2a_full training start...")
r = requests.post(url, json={'type': 'a2a_full'}, timeout=15)
print("Response:", r.json())
print("Status code:", r.status_code)

# Test A2A proj training
print("\nTesting a2a_proj training start...")
r = requests.post(url, json={'type': 'a2a_proj'}, timeout=15)
print("Response:", r.json())
print("Status code:", r.status_code)

# Test T2A training
print("\nTesting t2a training start...")
r = requests.post(url, json={'type': 't2a'}, timeout=15)
print("Response:", r.json())
print("Status code:", r.status_code)
