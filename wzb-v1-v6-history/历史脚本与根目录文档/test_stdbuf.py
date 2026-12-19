import requests
import time

BASE = 'http://REDACTED_REMOTE_HOST:5000'

print("Stopping any existing training...")
requests.post(f'{BASE}/api/training/stop')
time.sleep(2)

print("Starting T2A training with stdbuf fix...")
r = requests.post(f'{BASE}/api/training/start', json={'type': 't2a'}, timeout=30)
print(f"Start response: {r.json()}")

if not r.json().get('success'):
    print("Failed to start")
    exit(1)

print("\nWaiting 60 seconds for training to produce Epoch output...")
for i in range(12):
    time.sleep(5)
    
    # Check log
    r = requests.get(f'{BASE}/api/log?lines=20', timeout=10)
    log = r.json()
    if log.get('success'):
        content = log['data']['content']
        if 'Epoch:' in content:
            print(f"\n✓ SUCCESS! Epoch line found at {i*5+5}s!")
            for line in content.strip().split('\n'):
                if 'Epoch:' in line:
                    print(f"  {line}")
            break
        else:
            lines = content.strip().split('\n')
            if lines and lines[-1].strip():
                print(f"  {i*5+5}s: {lines[-1][:80]}")

print("\nTest complete!")
