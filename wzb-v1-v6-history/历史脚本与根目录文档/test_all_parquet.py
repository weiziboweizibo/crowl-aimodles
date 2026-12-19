import pyarrow.parquet as pq

# Test all parquet files
files = [
    'DATA_ROOT/minimind-o/dataset/sft_a2a.parquet',
    'DATA_ROOT/minimind-o/dataset/sft_t2a.parquet',
    'DATA_ROOT/minimind-o/minimind-o-master/dataset/sft_t2a_mini.parquet',
]

for f in files:
    try:
        t = pq.read_table(f)
        print(f"✓ {f.split('/')[-1]}: {t.num_rows} rows, {t.num_columns} cols")
    except Exception as e:
        print(f"✗ {f.split('/')[-1]}: {str(e)[:60]}")
