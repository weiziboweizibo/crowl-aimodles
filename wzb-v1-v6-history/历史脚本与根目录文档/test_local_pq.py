import pyarrow.parquet as pq
import os

f = "C:/Users/REDACTED_USER/Desktop/WZB-MODLE/数据集/sft_a2a.parquet"
print(f"Testing: {f}")
print(f"  Size: {os.path.getsize(f)/1024/1024:.2f} MB")
try:
    t = pq.read_table(f)
    print(f"  SUCCESS: {len(t)} rows, {t.num_columns} columns")
    print(f"  Columns: {t.column_names}")
except Exception as e:
    print(f"  ERROR: {e}")