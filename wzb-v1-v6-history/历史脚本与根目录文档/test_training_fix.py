import requests
import time

BASE = 'http://REDACTED_REMOTE_HOST:5000'

# Stop any existing training
print("Stopping any existing training...")
requests.post(f'{BASE}/api/training/stop')
time.sleep(2)

# Start T2A training
print("\nStarting T2A training...")
r = requests.post(f'{BASE}/api/training/start', json={'type': 't2a'}, timeout=20)
print(f"Start response: {r.json()}")

if not r.json().get('success'):
    print("Failed to start training")
    exit(1)

# Wait for training to initialize
print("Waiting 10 seconds for training to initialize...")
time.sleep(10)

# Check if training process is running
print("\nChecking training processes...")
r = requests.get(f'{BASE}/api/processes', timeout=15)
print(f"Process status: {r.json()}")

# Check training log
print("\nChecking training log (last 30 lines)...")
r = requests.get(f'{BASE}/api/log?lines=30', timeout=15)
log_data = r.json()
if log_data.get('success'):
    print(log_data['data']['content'][-1500:] if len(log_data['data']['content']) > 1500 else log_data['data']['content'])

# Check progress
print("\nChecking training progress...")
r = requests.get(f'{BASE}/api/progress', timeout=15)
prog_data = r.json()
if prog_data.get('success'):
    print(f"Progress: {prog_data['data']}")
else:
    print(f"Progress fetch failed: {prog_data}")

print("\nTest complete!")
