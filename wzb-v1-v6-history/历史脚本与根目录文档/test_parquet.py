import pyarrow.parquet as pq
import os

file_path = 'DATA_ROOT/minimind-o/minimind-o-master/dataset/sft_a2a_mini.parquet'
print(f"File exists: {os.path.exists(file_path)}")
print(f"File size: {os.path.getsize(file_path)} bytes")

try:
    table = pq.read_table(file_path)
    print(f"✓ Parquet file is valid!")
    print(f"  Rows: {table.num_rows}")
    print(f"  Columns: {table.num_columns}")
    print(f"  Column names: {table.column_names}")
except Exception as e:
    print(f"✗ Error reading parquet: {e}")
