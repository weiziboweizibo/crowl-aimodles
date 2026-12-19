import requests
import time

BASE = 'http://REDACTED_REMOTE_HOST:5000'

# Stop any existing training and clear log
print("Stopping any existing training...")
requests.post(f'{BASE}/api/training/stop')
time.sleep(5)

# Clear the log file
requests.post(f'{BASE}/api/log/clear')

# Start BriLLM T2A Mini training
print("\nStarting BriLLM T2A Mini training (fresh)...")
r = requests.post(f'{BASE}/api/training/start', json={'type': 'brillm_t2a'}, timeout=30)
print(f"Start response: {r.json()}")

if r.json().get('success'):
    print("Waiting 30 seconds for training to initialize and produce output...")
    time.sleep(30)
    
    # Check log
    r = requests.get(f'{BASE}/api/log?lines=50', timeout=15)
    log = r.json()
    if log.get('success'):
        content = log['data']['content']
        print(f"\n=== Log Output (last 1500 chars) ===")
        print(content[-1500:] if len(content) > 1500 else content)
    
    # Check process
    r = requests.get(f'{BASE}/api/processes', timeout=15)
    print(f"\nProcess status: {r.json()['data']}")
else:
    print("Failed to start!")
