import requests
import time

BASE = 'http://REDACTED_REMOTE_HOST:5000'

# Stop any existing training
requests.post(f'{BASE}/api/training/stop')
time.sleep(2)

# Start T2A training
print("Starting T2A training test...")
r = requests.post(f'{BASE}/api/training/start', json={'type': 't2a'}, timeout=15)
print(f"Start response: {r.json()}")

if not r.json().get('success'):
    print("Failed to start training")
    exit(1)

# Wait 15 seconds for training to initialize and run a few steps
print("Waiting 15 seconds for training to run...")
time.sleep(15)

# Check the log
r = requests.get(f'{BASE}/api/log?lines=50', timeout=15)
log_data = r.json()
if log_data.get('success'):
    print("\n=== Training Log ===")
    print(log_data['data']['content'][:2000])

# Check if it's still running
r = requests.get(f'{BASE}/api/processes', timeout=15)
proc_data = r.json()
print(f"\nProcess status: {proc_data['data']}")

# Try to get progress
r = requests.get(f'{BASE}/api/progress', timeout=15)
prog_data = r.json()
if prog_data.get('success'):
    print(f"Training progress: {prog_data['data']}")
else:
    print("No progress data yet")
