import json
import os
from pathlib import Path

import duckdb
import pandas as pd

from medallion_agents import LocalOllamaClient

OWNER = "Shyamsundar Mudavath | Senior Data Engineer | AI Engineer"

def generate_sample_stage_tasks(parquet_path: Path) -> pd.DataFrame:
    """Create realistic Spark task-level telemetry across 4 stages (Skew, Spill, GC, Healthy)."""
    rows = []

    # Stage 1: DATA SKEW STRAGGLER (15 tasks ~12s, 1 straggler task 185s with massive shuffle read)
    for t in range(16):
        is_straggler = t == 15
        rows.append({
            "job_name": "gold_customer_360_marts",
            "run_id": 991045,
            "stage_id": 101,
            "stage_name": "SortMergeJoin on customer_id",
            "task_id": t,
            "duration_sec": 185.0 if is_straggler else round(11.0 + (t % 4) * 0.8, 1),
            "shuffle_read_mb": 4200.0 if is_straggler else round(140.0 + (t % 3) * 15.0, 1),
            "disk_spill_mb": 1800.0 if is_straggler else 0.0,
            "gc_time_sec": 14.0 if is_straggler else 0.5,
            "hot_key_sample": "customer_id = NULL / 'UNKNOWN'" if is_straggler else "distributed_keys",
        })

    # Stage 2: SHUFFLE SPILL STAGGER (All tasks spilling heavily to disk due to low shuffle partitions)
    for t in range(8):
        rows.append({
            "job_name": "silver_orders_cdc_dedup",
            "run_id": 991046,
            "stage_id": 204,
            "stage_name": "WindowDeduplicate (ROW_NUMBER)",
            "task_id": t,
            "duration_sec": round(78.0 + (t % 3) * 6.0, 1),
            "shuffle_read_mb": round(950.0 + (t % 2) * 80.0, 1),
            "disk_spill_mb": round(620.0 + (t % 3) * 90.0, 1),
            "gc_time_sec": 5.0,
            "hot_key_sample": "wide_schema_220_cols",
        })

    # Stage 3: JVM GC PAUSE STAGGLER (High GC overhead > 30% of task duration)
    for t in range(8):
        is_gc = t == 7
        rows.append({
            "job_name": "bronze_kafka_clickstream_ingest",
            "run_id": 991047,
            "stage_id": 302,
            "stage_name": "FromJSON Nested Array Explode",
            "task_id": t,
            "duration_sec": 92.0 if is_gc else 24.0,
            "shuffle_read_mb": 310.0,
            "disk_spill_mb": 0.0,
            "gc_time_sec": 34.0 if is_gc else 1.2,
            "hot_key_sample": "deeply_nested_json_payload",
        })

    # Stage 4: HEALTHY BALANCED STAGE
    for t in range(12):
        rows.append({
            "job_name": "finops_cluster_audit_pipeline",
            "run_id": 991048,
            "stage_id": 401,
            "stage_name": "DeltaMerge Billing Summary",
            "task_id": t,
            "duration_sec": round(8.5 + (t % 3) * 0.4, 1),
            "shuffle_read_mb": round(85.0 + (t % 2) * 5.0, 1),
            "disk_spill_mb": 0.0,
            "gc_time_sec": 0.3,
            "hot_key_sample": "balanced",
        })

    df = pd.DataFrame(rows)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(":memory:")
    try:
        con.register("tasks_df", df)
        con.execute(f"COPY tasks_df TO '{parquet_path.as_posix()}' (FORMAT PARQUET)")
    finally:
        con.close()
    return df

def analyze_stages_with_duckdb(parquet_path: Path, model: str = "qwen2.5:3b") -> pd.DataFrame:
    """Use DuckDB window/percentile SQL to detect stage stagger, data skew, spill & GC bottlenecks."""
    con = duckdb.connect(":memory:")
    try:
        query = f"""
        WITH stage_agg AS (
            SELECT
                job_name,
                run_id,
                stage_id,
                stage_name,
                COUNT(*) AS total_tasks,
                ROUND(MEDIAN(duration_sec), 1) AS median_sec,
                ROUND(QUANTILE_CONT(duration_sec, 0.95), 1) AS p95_sec,
                ROUND(MAX(duration_sec), 1) AS max_sec,
                ROUND(MAX(duration_sec) / NULLIF(MEDIAN(duration_sec), 0), 2) AS duration_skew_ratio,
                ROUND(MAX(shuffle_read_mb) / NULLIF(AVG(shuffle_read_mb), 0), 2) AS data_skew_ratio,
                ROUND(SUM(disk_spill_mb), 1) AS total_spill_mb,
                ROUND(MAX(gc_time_sec / NULLIF(duration_sec, 0)) * 100, 1) AS max_gc_pct,
                MAX(hot_key_sample) AS suspected_driver
            FROM '{parquet_path.as_posix()}'
            GROUP BY job_name, run_id, stage_id, stage_name
        )
        SELECT
            *,
            CASE
                WHEN duration_skew_ratio >= 5.0 AND data_skew_ratio >= 3.0 THEN 'DATA_SKEW_STRAGGLER'
                WHEN total_spill_mb > 1024 THEN 'SHUFFLE_SPILL_STAGGER'
                WHEN max_gc_pct >= 25.0 THEN 'JVM_GC_PAUSE_STAGGER'
                WHEN duration_skew_ratio >= 3.0 THEN 'COMPUTE_OR_IO_STRAGGLER'
                ELSE 'HEALTHY_STAGE'
            END AS stagger_root_cause,
            CASE
                WHEN duration_skew_ratio >= 5.0 AND data_skew_ratio >= 3.0 THEN
                    'Enable spark.sql.adaptive.skewJoin.enabled=true, isolate NULL/default keys before join, or apply key salting.'
                WHEN total_spill_mb > 1024 THEN
                    'Set spark.sql.shuffle.partitions=auto, broadcast dimension tables (<100MB), or prune unused columns before shuffle.'
                WHEN max_gc_pct >= 25.0 THEN
                    'Enable Photon acceleration (off-heap C++) or reduce executor cores per worker to increase RAM per task slot.'
                WHEN duration_skew_ratio >= 3.0 THEN
                    'Enable spark.speculation=true to launch duplicate tasks on healthy workers.'
                ELSE 'Balanced stage — no tuning required.'
            END AS exact_spark_remedy
        FROM stage_agg
        ORDER BY duration_skew_ratio DESC, total_spill_mb DESC
        """
        summary_df = con.execute(query).df()
    finally:
        con.close()

    # Guardrailed LLM enrichment anchored strictly to the deterministic Verified Remedy
    llm = LocalOllamaClient(model=model)
    ai_notes = []
    for _, row in summary_df.iterrows():
        if row["stagger_root_cause"] == "HEALTHY_STAGE":
            ai_notes.append("Optimal task distribution.")
            continue
        try:
            res = llm.ask_json(
                'You are a Principal Spark/Databricks Performance Engineer. '
                'Based strictly on the Verified Remedy provided, return JSON {"tuning_tip": "1 concise sentence giving the exact PySpark code or Spark config to implement that remedy"}. '
                'NEVER suggest partitionBy on high-cardinality IDs and NEVER suggest lowering shuffle partitions for disk spill.',
                f"Job: {row['job_name']} | Stage: {row['stage_name']} | Cause: {row['stagger_root_cause']} | "
                f"Driver: {row['suspected_driver']} | Verified Remedy: {row['exact_spark_remedy']}",
            )
            ai_notes.append(res.get("tuning_tip", row["exact_spark_remedy"]))
        except Exception:
            ai_notes.append(row["exact_spark_remedy"])

    summary_df["ai_tuning_recommendation"] = ai_notes
    return summary_df

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    pq_file = root / "data" / "spark_stage_tasks.parquet"

    print(f"=== Stage Staggering & Data Skew Analyzer | {OWNER} ===")
    generate_sample_stage_tasks(pq_file)
    report_df = analyze_stages_with_duckdb(pq_file, os.getenv("OLLAMA_MODEL", "qwen2.5:3b"))

    out_json = root / "samples" / "stage_skew_report.json"
    out_json.parent.mkdir(exist_ok=True)
    out_json.write_text(report_df.to_json(orient="records", indent=2), encoding="utf-8")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 140)
    print(report_df[["job_name", "stage_name", "median_sec", "max_sec", "duration_skew_ratio", "data_skew_ratio", "total_spill_mb", "stagger_root_cause"]])
    print("\n--- Exact Remedies & AI Tuning Recommendations ---")
    for _, r in report_df.iterrows():
        if r["stagger_root_cause"] != "HEALTHY_STAGE":
            print(f"\n[{r['stagger_root_cause']}] {r['job_name']} -> {r['stage_name']}")
            print(f"  Rule Remedy : {r['exact_spark_remedy']}")
            print(f"  AI Tuning   : {r['ai_tuning_recommendation']}")
