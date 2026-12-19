import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'CUDA version: {torch.version.cuda}')
else:
    # Check if CUDA libraries exist
    import os
    cuda_lib = os.path.join(os.path.dirname(torch.__file__), 'lib', 'cuda')
    print(f'Torch dir: {torch.__file__}')
    try:
        files = os.listdir(os.path.dirname(torch.__file__))
        cuda_files = [f for f in files if 'cuda' in f.lower()]
        print(f'CUDA-related files: {cuda_files[:10]}')
    except:
        pass
