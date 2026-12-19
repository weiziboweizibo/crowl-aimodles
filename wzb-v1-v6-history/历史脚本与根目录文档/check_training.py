import re, sys

logfile = '/REDACTED_HOME/minimind-o-master/training_v52_04b_textonly.log'
with open(logfile, 'r', errors='ignore') as f:
    content = f.read()

lines = content.split('\n')
# Find real log lines (not tqdm \r)
log_lines = [l for l in lines if l.startswith('[') and ('loss' in l or 'Epoch' in l or 'NaN' in l or 'WARN' in l or 'ERR' in l or 'Saved' in l or 'D]' in l)]
print(f"=== Log lines with data: {len(log_lines)} ===")
for l in log_lines[-30:]:
    print(l)

# Epoch summaries
epoch_lines = [l for l in lines if 'Epoch' in l and 'Loss' in l]
print(f"\n=== Epoch summaries: {len(epoch_lines)} ===")
for l in epoch_lines[-10:]:
    print(l)

# File size
import os
size_mb = os.path.getsize(logfile) / (1024*1024)
print(f"\n=== Log file size: {size_mb:.1f} MB ===")
print(f"=== Total lines in log: {len(lines)} ===")
