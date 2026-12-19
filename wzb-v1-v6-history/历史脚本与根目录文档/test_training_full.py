import requests
import time

url = 'http://REDACTED_REMOTE_HOST:5000/api/training/start'

# Test A2A full parameter training
print("Testing a2a_full training start...")
r = requests.post(url, json={'type': 'a2a_full'}, timeout=15)
print("Response:", r.json())
print("Status code:", r.status_code)

# Wait for training to initialize
print("\nWaiting 5 seconds for training to start...")
time.sleep(5)

# Check if training process is running
r = requests.get('http://REDACTED_REMOTE_HOST:5000/api/processes', timeout=15)
print("\nProcess status:", r.json())

# Check training log
r = requests.get('http://REDACTED_REMOTE_HOST:5000/api/log?lines=30', timeout=15)
data = r.json()
if data.get('success'):
    print("\nTraining log (first 1000 chars):")
    print(data['data']['content'][:1000])
else:
    print("Log fetch failed:", data)
