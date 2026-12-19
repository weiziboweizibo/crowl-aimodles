import paramiko, os

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_GPU_HOST', port=22, username='REDACTED_USER')

# Get remote file size
stdin, stdout, stderr = ssh.exec_command("stat -c%s /REDACTED_HOME/minimind-o-master/checkpoints_v52_04b_textonly/best_epoch_18.pt", timeout=10)
remote_size = int(stdout.read().decode().strip())

local_path = r'c:\Users\REDACTED_USER\Desktop\WZB-MODLE\chat_app\checkpoints\best_epoch_18.pt'
local_size = os.path.getsize(local_path)

print(f'Remote size: {remote_size} bytes ({remote_size/1048576:.1f} MB)')
print(f'Local size:  {local_size} bytes ({local_size/1048576:.1f} MB)')
print(f'Match: {remote_size == local_size}')

if local_size != remote_size:
    print('\nFile sizes differ! Need to re-download.')
else:
    # Try loading with torch to see actual error
    import torch
    try:
        ckpt = torch.load(local_path, map_location='cpu', weights_only=False)
        print(f'\nCheckpoint loaded OK!')
        print(f'Keys: {list(ckpt.keys())}')
    except Exception as e:
        print(f'\nTorch load error: {e}')

ssh.close()
