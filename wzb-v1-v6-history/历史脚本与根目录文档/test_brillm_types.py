import requests
import time

BASE = 'http://REDACTED_REMOTE_HOST:5000'

print("Testing BriLLM training types...")
print("=" * 50)

# Test all BriLLM training types
for name, train_type in [
    ("BriLLM T2A Mini", "brillm_t2a"),
    ("BriLLM T2A Full", "brillm_t2a_full"),
    ("BriLLM A2A Proj", "brillm_a2a_proj"),
    ("BriLLM A2A Full", "brillm_a2a_full")
]:
    print(f"\nTesting: {name} ({train_type})")
    r = requests.post(f'{BASE}/api/training/start', json={'type': train_type}, timeout=30)
    result = r.json()
    
    if result.get('success'):
        print(f"  ✓ Started successfully!")
        print(f"  Log file: {result.get('log_file', 'N/A')}")
        
        # Stop it to free resources for next test
        time.sleep(3)
        requests.post(f'{BASE}/api/training/stop')
        time.sleep(5)
    else:
        print(f"  ✗ Failed: {result.get('error', 'Unknown error')}")

print("\n" + "=" * 50)
print("All BriLLM training types tested!")
