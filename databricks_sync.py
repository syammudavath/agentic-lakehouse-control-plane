import json
import os
import random
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

from medallion_agents import LocalOllamaClient

OWNER = "Shyamsundar Mudavath | Senior Data Engineer | AI Engineer"

PIPELINE_CATALOG = [
    {
        "job_id": 10101,
        "job_name": "bronze_kafka_clickstream_ingest",
        "pipeline_type": "Lakeflow Streaming",
        "sla_sec": 600,
        "scenarios": [
            ("FAILED", "UNEXPECTED_FAILURE", "TASK_TIMEOUT", 1850.0, "Task stage 4 exceeded 1800s timeout reading Kafka partition 12."),
            ("SUCCEEDED", "NONE", "NONE", 320.0, "Micro-batch committed 48,200 events."),
        ],
    },
    {
        "job_id": 10102,
        "job_name": "silver_orders_cdc_dedup",
        "pipeline_type": "Delta MERGE Pipeline",
        "sla_sec": 900,
        "scenarios": [
            ("SUCCEEDED", "NONE", "NONE", 410.0, "MERGE INTO silver.orders completed cleanly (0 duplicates)."),
            ("FAILED", "UNEXPECTED_FAILURE", "INVALID_CONFIG", 45.0, "AnalysisException: Cannot resolve column 'order_ts' in source schema."),
        ],
    },
    {
        "job_id": 10103,
        "job_name": "gold_customer_360_marts",
        "pipeline_type": "Gold Materialized View",
        "sla_sec": 1200,
        "scenarios": [
            ("FAILED", "UNEXPECTED_FAILURE", "DRIVER_OUT_OF_MEMORY", 1590.0, "SparkException: Driver OutOfMemoryError during broadcast hash join."),
            ("SUCCEEDED", "NONE", "NONE", 680.0, "Refreshed gold.customer_360 (1.2M rows)."),
        ],
    },
    {
        "job_id": 10104,
        "job_name": "ml_churn_feature_store_sync",
        "pipeline_type": "Feature Engineering Job",
        "sla_sec": 600,
        "scenarios": [
            ("FAILED", "UNEXPECTED_FAILURE", "PERMISSION_DENIED", 22.0, "PERMISSION_DENIED: User lacks SELECT privilege on catalog 'prod_ml.features'."),
            ("SUCCEEDED", "NONE", "NONE", 290.0, "Published 42 features to online store."),
        ],
    },
    {
        "job_id": 10105,
        "job_name": "finops_cluster_audit_pipeline",
        "pipeline_type": "Governance & Cost Audit",
        "sla_sec": 300,
        "scenarios": [
            ("FAILED", "UNEXPECTED_FAILURE", "MAX_CONCURRENT_RUNS_EXCEEDED", 950.0, "Run skipped/staggered: max_concurrent_runs=1 already active for 950s."),
            ("SUCCEEDED", "NONE", "NONE", 140.0, "System billing tables aggregated."),
        ],
    },
]

def classify_rule_based(termination_type: str, termination_code: str) -> tuple[str, str, str]:
    t_type = (termination_type or "").upper()
    t_code = (termination_code or "").upper()

    if t_type == "UNEXPECTED_FAILURE" and ("CLUSTER" in t_code or "COMPUTE" in t_code):
        return ("Compute/cluster startup failure", "HIGH", "Check compute policy/cluster config and quota; retry the run.")
    if "TIMEOUT" in t_code:
        return ("Task or job timeout — run exceeded its allowed time", "HIGH", "Increase task timeout, profile slow stages, or repartition skewed keys.")
    if "PERMISSION" in t_code:
        return ("Permission denied — run-as principal lacks Unity Catalog access", "MEDIUM", "Grant SELECT/MODIFY on the target catalog/schema to the job run-as principal.")
    if "MEMORY" in t_code:
        return ("Out of memory on the driver or executor compute", "HIGH", "Disable broadcast join or scale up driver/worker memory.")
    if "CONCURRENT" in t_code:
        return ("Maximum concurrent runs limit exceeded (Pipeline Staggered)", "HIGH", "Stagger job schedule or raise max_concurrent_runs in workflow settings.")
    if "INVALID" in t_code or "CONFIG" in t_code:
        return ("Invalid job or schema configuration", "MEDIUM", "Fix schema mismatch or job parameter flagged in run error and re-run.")
    return ("Unclassified failure — inspect run logs", "LOW", "Open run logs and inspect stack trace.")

def fetch_live_databricks_runs(host: str, token: str, limit: int = 15) -> list[dict]:
    url = f"{host.rstrip('/')}/api/2.1/jobs/runs/list?completed_only=true&limit={limit}"
    req = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    results = []
    for run in data.get("runs", []):
        state = run.get("state", {})
        res_state = state.get("result_state", "UNKNOWN")
        dur_sec = round((run.get("run_duration", 0)) / 1000, 1)
        results.append({
            "job_id": run.get("job_id"),
            "run_id": run.get("run_id"),
            "job_name": run.get("run_name", f"job_{run.get('job_id')}"),
            "pipeline_type": "Databricks Live Workflow",
            "result_state": res_state,
            "termination_type": state.get("termination_code", {}).get("type", "NONE"),
            "termination_code": state.get("termination_code", {}).get("code", "NONE"),
            "state_message": state.get("state_message", ""),
            "duration_sec": dur_sec,
            "sla_sec": 1200,
            "is_staggered": dur_sec > 1200,
            "run_page_url": run.get("run_page_url", ""),
            "synced_at": datetime.now(timezone.utc).isoformat(),
        })
    return results

def generate_simulated_workspace_runs() -> list[dict]:
    """Simulate a batch of runs across all 5 Databricks pipelines."""
    now_iso = datetime.now(timezone.utc).isoformat()
    runs = []
    for idx, pipe in enumerate(PIPELINE_CATALOG):
        # Guarantee at least 2 failures/staggers + healthy runs on each sync
        chosen = pipe["scenarios"][0] if idx in (0, 2, 3, 4) else random.choice(pipe["scenarios"])
        res_state, t_type, t_code, dur_sec, msg = chosen
        run_id = int(datetime.now().strftime("%H%M%S")) * 10 + idx
        runs.append({
            "job_id": pipe["job_id"],
            "run_id": run_id,
            "job_name": pipe["job_name"],
            "pipeline_type": pipe["pipeline_type"],
            "result_state": res_state,
            "termination_type": t_type,
            "termination_code": t_code,
            "state_message": msg,
            "duration_sec": dur_sec,
            "sla_sec": pipe["sla_sec"],
            "is_staggered": dur_sec > pipe["sla_sec"],
            "run_page_url": f"https://databricks.com{pipe['job_id']}/run/{run_id}",
            "synced_at": now_iso,
        })
    return runs

def sync_databricks_workspace(data_dir: Path, model: str = "qwen2.5:3b") -> dict:
    quarantine_dir = data_dir / "quarantine"
    quarantine_dir.mkdir(parents=True, exist_ok=True)
    history_pq = data_dir / "databricks_runs.parquet"

    host = os.getenv("DATABRICKS_HOST", "").strip()
    token = os.getenv("DATABRICKS_TOKEN", "").strip()

    if host and token:
        runs = fetch_live_databricks_runs(host, token)
        mode = "LIVE_DATABRICKS_WORKSPACE"
    else:
        runs = generate_simulated_workspace_runs()
        mode = "DATABRICKS_FREE_EDITION_SIMULATOR"

    new_df = pd.DataFrame(runs)
    if history_pq.exists():
        old_df = duckdb.sql(f"SELECT * FROM '{history_pq.as_posix()}'").df()
        combined = pd.concat([old_df, new_df], ignore_index=True).drop_duplicates(subset=["run_id"], keep="last")
    else:
        combined = new_df

    con = duckdb.connect(":memory:")
    try:
        con.register("combined_df", combined)
        con.execute(f"COPY combined_df TO '{history_pq.as_posix()}' (FORMAT PARQUET)")
    finally:
        con.close()

    llm = LocalOllamaClient(model=model)
    cache: dict[str, str] = {}
    new_incidents = 0

    for r in runs:
        if r["result_state"] != "FAILED" and not r["is_staggered"]:
            continue

        report_file = quarantine_dir / f"dbx_run_{r['run_id']}_diagnosis.json"
        if report_file.exists():
            continue

        root_cause, confidence, rule_action = classify_rule_based(r["termination_type"], r["termination_code"])
        sig = f"DBX:{r['job_name']}:{r['termination_code']}"

        if sig in cache:
            ai_diag = f"[CACHED] {cache[sig]}"
        else:
            try:
                res = llm.ask_json(
                    'You are a Databricks reliability engineer. Return JSON {"diagnosis": "2 concise sentences with root cause and exact remediation"}.',
                    f"Pipeline: {r['job_name']} ({r['pipeline_type']}) | Code: {r['termination_code']} | Duration: {r['duration_sec']}s (SLA {r['sla_sec']}s) | Error: {r['state_message']}",
                )
                ai_diag = res.get("diagnosis", rule_action)
                cache[sig] = ai_diag
            except Exception:
                ai_diag = f"[RULE FALLBACK - {confidence}] {rule_action}"

        payload = {
            "timestamp": r["synced_at"],
            "architect": OWNER,
            "source": mode,
            "file": f"dbx_run_{r['run_id']}.parquet",
            "signature": sig,
            "issue": f"[{r['termination_code']}] {r['job_name']} (run_id={r['run_id']}) took {r['duration_sec']}s (SLA: {r['sla_sec']}s) — {root_cause}",
            "ai_diagnosis": f"{ai_diag} (Confidence: {confidence})",
            "run_page_url": r["run_page_url"],
        }
        report_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        new_incidents += 1

    return {
        "mode": mode,
        "total_pipelines_synced": len(runs),
        "new_incidents_created": new_incidents,
    }

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    summary = sync_databricks_workspace(root / "data", os.getenv("OLLAMA_MODEL", "qwen2.5:3b"))
    print(f"Sync Complete ({summary['mode']}): {summary['total_pipelines_synced']} pipeline runs synced, {summary['new_incidents_created']} AI diagnoses generated.")
