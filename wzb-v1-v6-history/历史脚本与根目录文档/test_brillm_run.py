import requests
import time

BASE = 'http://REDACTED_REMOTE_HOST:5000'

# Stop any existing training
print("Stopping any existing training...")
requests.post(f'{BASE}/api/training/stop')
time.sleep(5)

# Start BriLLM T2A Mini training
print("\nStarting BriLLM T2A Mini training...")
r = requests.post(f'{BASE}/api/training/start', json={'type': 'brillm_t2a'}, timeout=30)
print(f"Start response: {r.json()}")

if r.json().get('success'):
    print("Waiting 20 seconds for training to initialize...")
    time.sleep(20)
    
    # Check log
    r = requests.get(f'{BASE}/api/log?lines=30', timeout=15)
    log = r.json()
    if log.get('success'):
        content = log['data']['content']
        print(f"\nLog output (last 1000 chars):")
        print(content[-1000:] if len(content) > 1000 else content)
    
    # Check process
    r = requests.get(f'{BASE}/api/processes', timeout=15)
    print(f"\nProcess status: {r.json()['data']}")
    
    # Check GPU
    r = requests.get(f'{BASE}/api/gpu', timeout=15)
    gpu = r.json()
    if gpu.get('success'):
        data = gpu['data']
        print(f"GPU: {data.get('utilization', 'N/A')}%, Memory: {data.get('memory_used', 'N/A')}/{data.get('memory_total', 'N/A')}")
else:
    print("Failed to start!")
