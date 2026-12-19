import subprocess
import sys

# Use Python with requests to test the API via SSH
ssh_cmd = [
    "ssh", "REDACTED_USER@REDACTED_REMOTE_HOST",
    "python3", "-c",
    """
import requests
r = requests.post('http://localhost:5000/api/training/start', json={'type': 'a2a_full'})
print(r.json())
"""
]
result = subprocess.run(ssh_cmd, capture_output=True, text=True)
print("STDOUT:", result.stdout)
print("STDERR:", result.stderr)
print("RC:", result.returncode)
