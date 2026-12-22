import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

OWNER = "Shyamsundar Mudavath | Senior Data Engineer | AI Engineer"

def _worker_process_partition(args: tuple[int, int, bool]) -> dict:
    """Real OS worker process simulating a Spark executor task on partition `part_id`."""
    part_id, total_rows, use_salting_fix = args
    t0 = time.perf_counter()

    # Reproduce skewed key distribution: 85% of rows are 'NULL_CUSTOMER'
    # Without salting: Partition 0 receives all 85% hot keys; Partitions 1-3 get ~5% each.
    # With salting (key + '_' + bucket): All 4 partitions receive an equal 25% share.
    if use_salting_fix:
        rows_in_partition = total_rows // 4
        key_label = f"SALTED_BUCKET_{part_id}"
    else:
        rows_in_partition = int(total_rows * 0.85) if part_id == 0 else int(total_rows * 0.05)
        key_label = "NULL_CUSTOMER (HOT KEY)" if part_id == 0 else f"CUST_RANGE_{part_id}"

    # Simulate realistic CPU hash-join + serialization work per row
    checksum = 0
    for i in range(rows_in_partition):
        checksum ^= hash((key_label, i))

    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "task_partition_id": part_id,
        "partition_key_profile": key_label,
        "rows_processed": rows_in_partition,
        "shuffle_read_mb": round(rows_in_partition * 0.012, 1),
        "disk_spill_mb": round(max(0.0, (rows_in_partition - 120_000) * 0.008), 1),
        "duration_sec": elapsed,
    }

def run_local_stage_benchmark(use_salting_fix: bool) -> pd.DataFrame:
    mode_label = "SALTED_KEY_REMEDY" if use_salting_fix else "UNOPTIMIZED_SKEWED_RUN"
    total_rows = 400_000
    tasks = [(part_id, total_rows, use_salting_fix) for part_id in range(4)]

    t_stage_start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_worker_process_partition, tasks))
    total_stage_sec = round(time.perf_counter() - t_stage_start, 3)

    now_iso = datetime.now(timezone.utc).isoformat()
    for r in results:
        r["timestamp"] = now_iso
        r["mode"] = mode_label
        r["job_name"] = "silver_customer_skewed_agg"
        r["stage_name"] = "RepartitionAndJoin(customer_id)"
        r["total_stage_sec"] = total_stage_sec

    return pd.DataFrame(results)

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    pq_path = root / "data" / "live_spark_stages.parquet"
    pq_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"=== Real-Time Multi-Worker Stage Stagger & Key-Salting Benchmark | {OWNER} ===")
    print("Running 4 parallel worker processes (Unoptimized Skewed Stage vs. Salted-Key Fix)...")

    df_skewed = run_local_stage_benchmark(use_salting_fix=False)
    df_salted = run_local_stage_benchmark(use_salting_fix=True)
    combined = pd.concat([df_skewed, df_salted], ignore_index=True)

    con = duckdb.connect(":memory:")
    try:
        con.register("combined", combined)
        con.execute(f"COPY combined TO '{pq_path.as_posix()}' (FORMAT PARQUET)")

        summary = con.execute(f"""
            SELECT
                mode,
                COUNT(*) AS worker_tasks,
                MIN(rows_processed) AS min_rows,
                MAX(rows_processed) AS max_rows,
                ROUND(MEDIAN(duration_sec), 3) AS median_task_sec,
                ROUND(MAX(duration_sec), 3) AS max_task_sec,
                ROUND(MAX(duration_sec) / NULLIF(MEDIAN(duration_sec), 0), 2) AS skew_ratio,
                ROUND(SUM(disk_spill_mb), 1) AS total_spill_mb,
                CASE
                    WHEN MAX(duration_sec) / NULLIF(MEDIAN(duration_sec), 0) >= 3.0
                    THEN 'STAGGERED (DATA_SKEW_STRAGGLER)'
                    ELSE 'BALANCED_STAGE'
                END AS stage_health
            FROM '{pq_path.as_posix()}'
            GROUP BY mode
            ORDER BY skew_ratio DESC
        """).df()
    finally:
        con.close()

    print("\n--- Per-Task Execution Breakdown (Before vs. After Salting Remedy) ---")
    print(combined[["mode", "task_partition_id", "partition_key_profile", "rows_processed", "disk_spill_mb", "duration_sec"]].to_string(index=False))

    print("\n--- Real-Time Stage Stagger Diagnosis (DuckDB) ---")
    print(summary.to_string(index=False))
