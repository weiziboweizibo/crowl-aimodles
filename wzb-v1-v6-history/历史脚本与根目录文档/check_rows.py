import pyarrow.parquet as pq, os

d = 'MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/'
total = 0
for f in sorted(os.listdir(d)):
    if f.endswith('.parquet') and f != 'code.parquet':
        pf = pq.ParquetFile(os.path.join(d, f))
        n = pf.metadata.num_rows
        sz = os.path.getsize(os.path.join(d, f)) / 1e9
        total += n
        print(f'  {f}: {n:,} rows ({sz:.1f} GB)')
print(f'\n  TOTAL RAW ROWS: {total:,}')
print(f'  After 97.5% train split + min_text_len filter: ~{int(total*0.975*0.7):,} texts (est)')
print(f'  At BS=3: ~{int(total*0.975*0.7/3):,} steps/epoch (est)')
