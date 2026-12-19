import random
import time
from datetime import datetime
from pathlib import Path
import duckdb

incoming = Path("data/incoming")
incoming.mkdir(parents=True, exist_ok=True)

SCENARIOS = [
    ("healthy", "SELECT 201 AS job_id, 'dim_customers' AS job_name, 'SUCCEEDED' AS status, 'NONE' AS code, 95 AS duration_sec"),
    ("timeout_fail", "SELECT 202 AS job_id, 'fact_orders' AS job_name, 'FAILED' AS status, 'TASK_TIMEOUT' AS code, 3600 AS duration_sec"),
    ("oom_fail", "SELECT 203 AS job_id, 'agg_clickstream' AS job_name, 'FAILED' AS status, 'EXECUTOR_OUT_OF_MEMORY' AS code, 1420 AS duration_sec"),
    ("schema_drift", "SELECT 204 AS job_id, 'dim_products' AS job_name, 'SUCCEEDED' AS status"),  # missing code & duration_sec
]

print("Streaming simulated Parquet micro-batches into data/incoming/ every 6s... (Ctrl+C to stop)")
batch_num = 1
while True:
    kind, query = random.choice(SCENARIOS)
    ts = datetime.now().strftime("%H%M%S")
    tmp_file = incoming / f".tmp_batch_{batch_num}_{ts}.parquet"
    final_file = incoming / f"batch_{batch_num}_{kind}_{ts}.parquet"

    # Atomic write: write to .tmp then rename so watcher never reads a half-written file
    duckdb.sql(f"COPY ({query}) TO '{tmp_file.as_posix()}' (FORMAT PARQUET)")
    tmp_file.rename(final_file)

    print(f"[PRODUCER] Dropped {final_file.name}")
    batch_num += 1
    time.sleep(6)
