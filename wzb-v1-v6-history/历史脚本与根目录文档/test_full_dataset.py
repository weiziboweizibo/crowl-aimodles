import requests

BASE = 'http://REDACTED_REMOTE_HOST:5000'

# Test full dataset training types
for name, train_type in [("T2A Full", "t2a_full"), ("A2A Full Dataset", "a2a_full_dataset")]:
    print(f"\nTesting {name} ({train_type})...")
    r = requests.post(f'{BASE}/api/training/start', json={'type': train_type}, timeout=15)
    print(f"Response: {r.json()}")
    print(f"Status: {r.status_code}")
