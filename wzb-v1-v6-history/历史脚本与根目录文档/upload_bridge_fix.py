#!/usr/bin/env python3
"""Upload fixed model_v52_3b.py to server via base64 encoding"""
import subprocess
import sys
import os
import base64
import tempfile

LOCAL_FILE = r"c:\Users\REDACTED_USER\Desktop\WZB-MODLE\minimind-o-master\model\model_v52_3b.py"
REMOTE_FILE = "/REDACTED_HOME/minimind-o-master/model/model_v52_3b.py"
SERVER = "REDACTED_USER@REDACTED_GPU_HOST"
SSH = r"C:\Windows\System32\OpenSSH\ssh.exe"
SCP = r"C:\Windows\System32\OpenSSH\scp.exe"

def main():
    print(f"[1/4] Reading local file: {LOCAL_FILE}")
    with open(LOCAL_FILE, 'rb') as f:
        file_data = f.read()
    
    file_size = len(file_data)
    print(f"       File size: {file_size:,} bytes ({file_size/1024:.1f} KB)")
    
    print(f"\n[2/4] Encoding to Base64...")
    encoded = base64.b64encode(file_data).decode('utf-8')
    enc_size = len(encoded)
    print(f"       Encoded size: {enc_size:,} chars ({enc_size/1024:.1f} KB)")
    
    tmp_remote = "/tmp/model_v52_3b_b64.txt"
    
    print(f"\n[3/4] Uploading to server {SERVER}...")
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.b64', delete=False, encoding='utf-8') as f:
        f.write(encoded)
        tmp_local = f.name
    
    try:
        scp_result = subprocess.run(
            [SCP, tmp_local, f'{SERVER}:{tmp_remote}'],
            capture_output=True, text=True, timeout=120
        )
        
        if scp_result.returncode != 0:
            print(f"       SCP error: {scp_result.stderr}")
            return False
        print(f"       Uploaded to {tmp_remote}")
    except subprocess.TimeoutExpired:
        print("       Timeout during upload!")
        return False
    finally:
        os.unlink(tmp_local)
    
    print(f"\n[4/4] Decoding on server...")
    decode_cmd = f"base64 -d {tmp_remote} > {REMOTE_FILE} && chmod 644 {REMOTE_FILE} && rm -f {tmp_remote} && echo 'OK'"
    
    result = subprocess.run(
        [SSH, SERVER, decode_cmd],
        capture_output=True, text=True, timeout=60
    )
    
    if result.returncode != 0:
        print(f"       Decode error: {result.stderr}")
        return False
    
    if 'OK' in result.stdout:
        print(f"       Successfully decoded to {REMOTE_FILE}")
        
        verify_cmd = f"wc -l {REMOTE_FILE}"
        vresult = subprocess.run([SSH, SERVER, verify_cmd], capture_output=True, text=True)
        print(f"\n[VERIFY] Server file: {vresult.stdout.strip()}")
        return True
    else:
        print(f"       Unexpected output: {result.stdout}")
        return False

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
