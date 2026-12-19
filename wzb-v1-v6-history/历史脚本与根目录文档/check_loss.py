import re

logfile = '/REDACTED_HOME/minimind-o-master/training_v52_04b_textonly.log'
with open(logfile, 'r', errors='ignore') as f:
    content = f.read()

lines = content.split('\n')

# Find timestamped print lines (these contain real loss data)
ts_lines = [l for l in lines if re.match(r'\[\d{4}-\d{2}-\d{2}', l)]
print(f"=== Found {len(ts_lines)} logged lines ===\n")

# Show last 20
for l in ts_lines[-20:]:
    print(l)

# Also check for debug/NaN/epoch summary
for pattern in [r'\[D\]', r'NaN', r'Epoch.*Loss', r'Saved']:
    matches = [l for l in lines if re.search(pattern, l)]
    if matches:
        print(f"\n--- Pattern '{pattern}' ({len(matches)} matches) ---")
        for m in matches[-5:]:
            print(m)

# Stats
print(f"\n=== Log stats ===")
print(f"Total file size: {len(content)/1024/1024:.1f} MB")
print(f"Total lines: {len(lines)}")

# Extract step count from tqdm
last_line = lines[-1] if lines else ""
m = re.search(r'Ep1:\s*(\d+)it', last_line)
if m:
    print(f"Current step (from tqdm): {m.group(1)}")
