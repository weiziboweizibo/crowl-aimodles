import requests
import time

BASE = 'http://REDACTED_REMOTE_HOST:5000'

# Stop any existing training
print("Stopping any existing training...")
requests.post(f'{BASE}/api/training/stop')
time.sleep(5)

# Test A2A Full Dataset
print("\nTesting A2A Full Dataset (a2a_full_dataset)...")
r = requests.post(f'{BASE}/api/training/start', json={'type': 'a2a_full_dataset'}, timeout=30)
print(f"Response: {r.json()}")

if r.json().get('success'):
    print("Waiting 15 seconds for training to start...")
    time.sleep(15)
    
    # Check log
    r = requests.get(f'{BASE}/api/log?lines=30', timeout=15)
    log = r.json()
    if log.get('success'):
        print(f"\nLog output:")
        print(log['data']['content'][-1000:] if len(log['data']['content']) > 1000 else log['data']['content'])
    
    # Check process
    r = requests.get(f'{BASE}/api/processes', timeout=15)
    print(f"\nProcess: {r.json()['data']}")
else:
    print("FAILED!")
