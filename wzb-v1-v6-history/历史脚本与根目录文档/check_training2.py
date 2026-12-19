import re

logfile = '/REDACTED_HOME/minimind-o-master/training_v52_04b_textonly.log'
with open(logfile, 'r', errors='ignore') as f:
    content = f.read()

lines = content.split('\n')

# Find all lines with [datetime] pattern (print statements, not tqdm)
time_lines = [l for l in lines if re.match(r'\[\d{4}-\d{2}-\d{2}', l)]
print(f"=== Timestamped log lines: {len(time_lines)} ===")

# Show first 20 and last 20
for l in time_lines[:20]:
    print(l)
print("...")
for l in time_lines[-20:]:
    print(l)

# Find D] debug lines  
debug_lines = [l for l in lines if '[D]' in l]
print(f"\n=== Debug lines: {len(debug_lines)} ===")
for l in debug_lines[:5]:
    print(l)

# Check for OOM or error lines
error_lines = [l for l in lines if 'OOM' in l or 'Error' in l or 'error' in l or 'Traceback' in l]
print(f"\n=== Error lines: {len(error_lines)} ===")
for l in error_lines[-20:]:
    print(l)

# Find where NaN started - show transition
nan_lines = [l for l in lines if 'NaN' in l]
print(f"\n=== Total NaN warnings: {len(nan_lines)} ===")
if nan_lines:
    print(f"First NaN: {nan_lines[0]}")
    print(f"Last 3 NaN: {nan_lines[-3:]}")
