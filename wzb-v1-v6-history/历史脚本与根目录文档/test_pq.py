import pyarrow.parquet as pq
import os

files = [
    "./dataset/sft_a2a.parquet",
    "./dataset/sft_t2a.parquet",
    "./dataset/sft_i2t.parquet"
]

for f in files:
    print(f"\nTesting: {f}")
    print(f"  Size: {os.path.getsize(f)/1024/1024:.2f} MB")
    try:
        t = pq.read_table(f)
        print(f"  SUCCESS: {len(t)} rows, {t.num_columns} columns")
        print(f"  Columns: {t.column_names}")
    except Exception as e:
        print(f"  ERROR: {e}")