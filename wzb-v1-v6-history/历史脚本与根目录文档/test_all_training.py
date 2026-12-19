import requests
import time

BASE = 'http://REDACTED_REMOTE_HOST:5000'

def test_training(name, train_type):
    print(f"\n{'='*50}")
    print(f"Testing: {name} ({train_type})")
    print(f"{'='*50}")
    
    # Clear previous log first
    requests.post(f'{BASE}/api/training/stop')
    time.sleep(1)
    
    # Start training
    r = requests.post(f'{BASE}/api/training/start', json={'type': train_type}, timeout=15)
    print(f"Start response: {r.json()}")
    
    if not r.json().get('success'):
        print(f"FAILED to start {train_type}")
        return False
    
    # Wait for training to initialize
    print("Waiting 8 seconds for training to start...")
    time.sleep(8)
    
    # Check processes
    r = requests.get(f'{BASE}/api/processes', timeout=15)
    proc_data = r.json()
    print(f"Process status: {proc_data['data']}")
    
    if not proc_data['data']['running']:
        # Training may have crashed immediately, check log
        r = requests.get(f'{BASE}/api/log?lines=30', timeout=15)
        log_data = r.json()
        print(f"Log output:")
        print(log_data['data']['content'][:1500])
        return False
    
    print(f"SUCCESS: {name} training is running!")
    return True

# Test all three training types
results = {}
results['t2a'] = test_training('T2A Mini', 't2a')
results['a2a_proj'] = test_training('A2A Audio Proj', 'a2a_proj')
results['a2a_full'] = test_training('A2A Full Params', 'a2a_full')

print(f"\n{'='*50}")
print("SUMMARY")
print(f"{'='*50}")
for name, success in results.items():
    status = "✅ WORKING" if success else "❌ FAILED"
    print(f"{name}: {status}")
