import urllib.request, json

BASE = 'http://localhost:8800'

# Load model
print('=== Loading Model ===')
data = json.dumps({
    "checkpoint_path": "c:\\Users\\REDACTED_USER\\Desktop\\WZB-MODLE\\chat_app\\checkpoints\\best_epoch_18.pt",
    "device": "cuda"
}).encode()
req = urllib.request.Request(f'{BASE}/api/model/load', data=data,
                               headers={'Content-Type': 'application/json'}, method='POST')
try:
    r = urllib.request.urlopen(req, timeout=300)  # 5 min timeout for loading
    result = json.loads(r.read().decode())
    print(json.dumps(result, ensure_ascii=False, indent=2))
except Exception as e:
    print(f'Error: {e}')
