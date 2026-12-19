#!/usr/bin/env python3
import pyarrow.parquet as pq, os, sys

base = "MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb"
results = []

for fname in sorted(os.listdir(base)):
    if not fname.endswith(".parquet"):
        continue
    fpath = os.path.join(base, fname)
    try:
        pf = pq.ParquetFile(fpath)
        schema = pf.schema_arrow
        nrg = pf.metadata.num_row_groups
        
        # 统计所有row_group的行数
        total_rows = 0
        for i in range(nrg):
            total_rows += pf.metadata.row_group(i).num_rows
        
        # 列信息
        cols_info = []
        for field in schema:
            cols_info.append(f"{field.name}:{field.type}")
        
        # 样例数据(第一行)
        sample = {}
        try:
            tbl = pq.read_table(fpath, rows=1)
            for cn in schema.names[:5]:
                val = tbl.column(cn)[0].as_py()
                s = str(val)[:120] if val else "(empty)"
                sample[cn] = s
        except:
            pass
        
        size_gb = os.path.getsize(fpath) / (1024**3)
        
        print(f"|||FILE|||{fname}")
        print(f"|||SIZE_GB|||{size_gb:.2f}")
        print(f"|||ROWS|||{total_rows}")
        print(f"|||ROW_GROUPS|||{nrg}")
        print(f"|||COLUMNS|||{'|'.join(schema.names)}")
        print(f"|||COL_TYPES|||{'||'.join(cols_info)}")
        for k, v in sample.items():
            print(f"|||SAMPLE_{k}|||{v}")
        print(f"|||ENDFILE|||")
        
    except Exception as e:
        print(f"|||ERROR|||{fname}: {e}")

# 总计
total_size = 0
for fn in os.listdir(base):
    if fn.endswith('.parquet'):
        total_size += os.path.getsize(os.path.join(base, fn))
print(f"|||TOTAL_DISK_GB|||{total_size/(1024**3):.2f}")
