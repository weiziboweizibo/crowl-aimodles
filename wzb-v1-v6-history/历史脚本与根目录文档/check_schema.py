import pyarrow.parquet as pq
import os

data_dir = 'MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/'
files = [f for f in os.listdir(data_dir) if f.endswith('.parquet')]

for fname in sorted(files):
    fpath = os.path.join(data_dir, fname)
    try:
        pf = pq.ParquetFile(fpath)
        schema = pf.schema_arrow
        print(f"\n=== {fname} ({os.path.getsize(fpath)/(1024**3):.1f} GB) ===")
        print(f"  Columns: {list(schema.names)}")
        print(f"  Row groups: {pf.metadata.num_row_groups}")
        # Read 1 row sample
        batch = next(pf.iter_batches(batch_size=1))
        df = batch.to_pandas()
        print(f"  Sample keys: {list(df.columns)}")
        for col in df.columns[:4]:
            val = df[col].iloc[0]
            val_str = str(val)[:100] if val is not None else 'None'
            print(f"    {col}: {val_str} (type={type(val).__name__})")
    except Exception as e:
        print(f"\n=== {fname}: ERROR - {e} ===")
