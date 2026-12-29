import json
import re
import shutil
import time
from pathlib import Path

import duckdb
import pandas as pd
import streamlit as st
from deltalake import DeltaTable

from databricks_sync import sync_databricks_workspace
from governance_agent import run_governance_audit
from live_spark_stagger_test import run_local_stage_benchmark
from stage_skew_analyzer import analyze_stages_with_duckdb, generate_sample_stage_tasks
from medallion_agents import build_medallion_pipeline
from self_learning_memory import LakehouseSelfLearningMemory

st.set_page_config(
    page_title="Shyamsundar Mudavath | Agentic Lakehouse Control Plane",
    page_icon=":material/hub:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Enterprise Control Plane Styling ---
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1440px;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 65%, #0c243c 100%);
        border: 1px solid #334155;
        border-left: 4px solid #38bdf8;
        border-radius: 10px;
        padding: 1.35rem 1.6rem;
        margin-bottom: 1.25rem;
        color: #f8fafc;
    }
    .hero-title {
        font-size: 1.6rem;
        font-weight: 700;
        margin: 0 0 0.3rem 0;
        letter-spacing: -0.02em;
        color: #ffffff;
    }
    .hero-sub {
        font-size: 0.9rem;
        color: #94a3b8;
        margin: 0;
    }
    .owner-badge {
        display: inline-block;
        background: rgba(56, 189, 248, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.35);
        color: #38bdf8;
        font-weight: 600;
        font-size: 0.75rem;
        letter-spacing: 0.04em;
        padding: 0.2rem 0.65rem;
        border-radius: 6px;
        margin-bottom: 0.6rem;
    }
    .kpi-card {
        background: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 8px;
        padding: 1rem 1.15rem;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.2);
    }
    .kpi-label {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        margin-bottom: 0.35rem;
        font-weight: 600;
    }
    .kpi-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.1;
    }
    .kpi-delta-ok { font-size: 0.76rem; color: #34d399; margin-top: 0.35rem; font-weight: 500; }
    .kpi-delta-warn { font-size: 0.76rem; color: #fbbf24; margin-top: 0.35rem; font-weight: 500; }
    .kpi-delta-err { font-size: 0.76rem; color: #f87171; margin-top: 0.35rem; font-weight: 500; }

    .stage-node {
        background: #0f172a;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 0.9rem 1rem;
        text-align: center;
    }
    .stage-node-ok { border-top: 3px solid #10b981; }
    .stage-node-warn { border-top: 3px solid #f59e0b; }
    .stage-node-err { border-top: 3px solid #ef4444; }
    .stage-node-idle { border-top: 3px solid #64748b; }
    .stage-title {
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        color: #cbd5e1;
        margin-bottom: 0.3rem;
    }
    .stage-stat {
        font-size: 1.05rem;
        font-weight: 700;
        color: #38bdf8;
    }
    .stage-meta {
        font-size: 0.73rem;
        color: #94a3b8;
        margin-top: 0.25rem;
    }

    .architect-card {
        background: linear-gradient(160deg, #0f172a, #1e293b);
        border: 1px solid #334155;
        border-left: 3px solid #38bdf8;
        border-radius: 8px;
        padding: 0.95rem 1rem;
        margin-bottom: 1rem;
    }
    .architect-name {
        font-size: 1.02rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0;
    }
    .architect-role {
        font-size: 0.8rem;
        color: #38bdf8;
        font-weight: 600;
        margin: 0.2rem 0 0 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INCOMING_DIR = DATA_DIR / "incoming"
PROCESSED_DIR = DATA_DIR / "processed"
QUARANTINE_DIR = DATA_DIR / "quarantine"
HEALED_DIR = DATA_DIR / "healed"
LAKEHOUSE_DIR = ROOT / "lakehouse_delta"
SAMPLES_DIR = ROOT / "samples"
DBX_RUNS_PQ = DATA_DIR / "databricks_runs.parquet"
MEMORY = LakehouseSelfLearningMemory(ROOT, auto_heal_threshold=3)

for d in (RAW_DIR, INCOMING_DIR, PROCESSED_DIR, QUARANTINE_DIR, HEALED_DIR, LAKEHOUSE_DIR, SAMPLES_DIR):
    d.mkdir(parents=True, exist_ok=True)

_FORBIDDEN_SQL = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|COPY|EXPORT|IMPORT|ATTACH|DETACH|INSTALL|LOAD)\b",
    re.IGNORECASE,
)

def query_parquet_glob(pattern: str) -> pd.DataFrame:
    files = list(DATA_DIR.glob(pattern))
    if not files:
        return pd.DataFrame()
    con = duckdb.connect(":memory:")
    try:
        glob_path = (DATA_DIR / pattern).as_posix()
        return con.execute(
            f"SELECT * FROM read_parquet('{glob_path}', union_by_name=true)"
        ).df()
    except Exception:
        return pd.DataFrame()
    finally:
        con.close()

def load_databricks_runs() -> pd.DataFrame:
    if not DBX_RUNS_PQ.exists():
        return pd.DataFrame()
    con = duckdb.connect(":memory:")
    try:
        return con.execute(
            f"SELECT * FROM '{DBX_RUNS_PQ.as_posix()}' ORDER BY synced_at DESC, job_id ASC"
        ).df()
    except Exception:
        return pd.DataFrame()
    finally:
        con.close()

def read_delta_layer(layer: str, table_name: str) -> tuple[pd.DataFrame, int | None]:
    table_path = LAKEHOUSE_DIR / layer / table_name
    if not (table_path / "_delta_log").exists():
        return pd.DataFrame(), None
    try:
        dt = DeltaTable(str(table_path))
        df = dt.to_pyarrow_table(engine="datafusion").to_pandas()
        return df, dt.version()
    except Exception:
        return pd.DataFrame(), None

def run_readonly_duckdb(sql: str) -> pd.DataFrame:
    clean = sql.strip().rstrip(";")
    if not re.match(r"^(SELECT|WITH|DESCRIBE|SUMMARIZE)\b", clean, re.IGNORECASE):
        raise ValueError("Only read-only SELECT, WITH, DESCRIBE, or SUMMARIZE queries are allowed.")
    if _FORBIDDEN_SQL.search(clean):
        raise ValueError("Query contains forbidden write or system keywords.")

    con = duckdb.connect(":memory:")
    try:
        con.execute(f"SET file_search_path = '{DATA_DIR.as_posix()}';")
        return con.execute(clean).df()
    finally:
        con.close()

def heal_schema_drift(parquet_path: Path, report_path: Path) -> str:
    con = duckdb.connect(":memory:")
    try:
        cols = {
            r[0]
            for r in con.execute(f"DESCRIBE SELECT * FROM '{parquet_path.as_posix()}'").fetchall()
        }
        select_exprs = [
            "job_id" if "job_id" in cols else "CAST(NULL AS INTEGER) AS job_id",
            "job_name" if "job_name" in cols else "CAST(NULL AS VARCHAR) AS job_name",
            "status" if "status" in cols else "'HEALED' AS status",
            "code" if "code" in cols else "'SCHEMA_BACKFILLED' AS code",
            "duration_sec" if "duration_sec" in cols else "0 AS duration_sec",
        ]
        out_path = PROCESSED_DIR / f"healed_{parquet_path.name}"
        con.execute(
            f"COPY (SELECT {', '.join(select_exprs)} FROM '{parquet_path.as_posix()}') "
            f"TO '{out_path.as_posix()}' (FORMAT PARQUET)"
        )
    finally:
        con.close()

    shutil.move(str(parquet_path), str(HEALED_DIR / parquet_path.name))
    if report_path.exists():
        report_path.unlink()
    learned = MEMORY.record_resolution(
        signature="SCHEMA_DRIFT:MISSING_CODE",
        issue=f"Schema drift on {parquet_path.name}",
        action_taken="AUTO_HEAL_SCHEMA_BACKFILL",
        engineer_note="Operator approved schema backfill to processed/",
    )
    auto_tag = " [PROMOTED TO AUTO-HEAL POLICY]" if learned["auto_heal_eligible"] else f" (Learned {learned['approval_count']}/3)"
    return f"Approved by Shyamsundar Mudavath: Schema healed -> {out_path.name}{auto_tag}"

def approve_retry(parquet_path: Path, report_path: Path) -> str:
    con = duckdb.connect(":memory:")
    try:
        out_path = PROCESSED_DIR / f"retried_{parquet_path.name}"
        con.execute(
            f"COPY (SELECT job_id, job_name, 'SUCCEEDED' AS status, 'RETRIED_OK' AS code, duration_sec "
            f"FROM '{parquet_path.as_posix()}') TO '{out_path.as_posix()}' (FORMAT PARQUET)"
        )
    finally:
        con.close()

    shutil.move(str(parquet_path), str(HEALED_DIR / parquet_path.name))
    if report_path.exists():
        report_path.unlink()
    learned = MEMORY.record_resolution(
        signature=f"TRANSIENT_FAILURE:{parquet_path.stem.split('_')[0].upper()}",
        issue=f"Transient job failure on {parquet_path.name}",
        action_taken="APPROVE_AND_RETRY",
        engineer_note="Operator approved retry promotion",
    )
    auto_tag = " [PROMOTED TO AUTO-RETRY POLICY]" if learned["auto_heal_eligible"] else f" (Learned {learned['approval_count']}/3)"
    return f"Approved by Shyamsundar Mudavath: Retried -> {out_path.name}{auto_tag}"

def detect_staggered_pipelines(stagger_sec: int, dbx_df: pd.DataFrame) -> list[dict]:
    now = time.time()
    staggered = []
    for f in sorted(INCOMING_DIR.glob("*.parquet")):
        if f.name.startswith("."):
            continue
        wait_sec = round(now - f.stat().st_mtime, 1)
        if wait_sec >= stagger_sec:
            staggered.append({
                "Pipeline": "Local Stream Ingestion",
                "Artifact / Run": f.name,
                "Stage": "INCOMING_QUEUE_BACKLOG",
                "Duration / Lag (s)": wait_sec,
                "Severity": "STAGGERED",
            })

    if not dbx_df.empty and "is_staggered" in dbx_df.columns:
        latest_dbx = dbx_df.drop_duplicates(subset=["job_name"], keep="first")
        for _, row in latest_dbx[latest_dbx["is_staggered"] == True].iterrows():
            staggered.append({
                "Pipeline": str(row["job_name"]),
                "Artifact / Run": f"run_id={row['run_id']}",
                "Stage": f"DATABRICKS ({row['pipeline_type']})",
                "Duration / Lag (s)": float(row["duration_sec"]),
                "Severity": f"SLA_STAGGER (>{row['sla_sec']}s)",
            })

    return staggered

# --- Sidebar Control Panel ---
with st.sidebar:
    st.markdown(
        """
        <div class="architect-card">
            <div style="font-size:0.7rem; color:#94a3b8; text-transform:uppercase; letter-spacing:0.06em;">Platform Architect</div>
            <p class="architect-name">Shyamsundar Mudavath</p>
            <p class="architect-role">Senior Data Engineer | AI Engineer</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("##### :material/cloud_sync: Databricks Workspace Sync")
    if st.button("Sync Databricks Pipelines", icon=":material/sync:", type="primary", use_container_width=True):
        with st.spinner("Syncing Databricks workflows & diagnosing failures..."):
            res = sync_databricks_workspace(DATA_DIR)
            st.toast(
                f"Synced {res['total_pipelines_synced']} pipelines ({res['new_incidents_created']} new AI diagnoses)",
                icon=":material/check_circle:",
            )
            st.rerun()

    st.divider()
    st.markdown("##### :material/tune: Telemetry Controls")
    auto_refresh = st.toggle("Live Auto-Refresh (3s)", value=False)
    stagger_threshold = st.slider("Queue Stagger Threshold (sec)", min_value=5, max_value=60, value=10, step=5)
    if st.button("Force Refresh UI", icon=":material/refresh:", use_container_width=True):
        st.rerun()

    st.divider()
    st.markdown("##### :material/layers: Architecture Stack")
    st.markdown(
        "- **Lakehouse:** Delta Lake (`deltalake`)\n"
        "- **Query Engine:** DuckDB OLAP\n"
        "- **Local LLM:** Ollama (`qwen2.5`)\n"
        "- **Governance:** Unity Catalog DDL\n"
        "- **Control Plane:** Streamlit"
    )

# --- Hero Header ---
st.markdown(
    """
    <div class="hero-banner">
        <div class="owner-badge">SHYAMSUNDAR MUDAVATH &bull; SENIOR DATA ENGINEER | AI ENGINEER</div>
        <h1 class="hero-title">Agentic Lakehouse &amp; Real-Time Pipeline Control Plane</h1>
        <p class="hero-sub">Unified Databricks &amp; local lakehouse monitoring, stagger/SLA telemetry, human-in-the-loop quarantine remediation, 3-agent Delta medallion orchestration, and DPDP/Unity Catalog PII governance.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Telemetry Gathering ---
incoming_files = [f for f in INCOMING_DIR.glob("*.parquet") if not f.name.startswith(".")]
processed_files = list(PROCESSED_DIR.glob("*.parquet"))
quarantine_files = list(QUARANTINE_DIR.glob("*.parquet"))
diagnosis_reports = sorted(
    QUARANTINE_DIR.glob("*_diagnosis.json"),
    key=lambda p: p.stat().st_mtime,
    reverse=True,
)
dbx_df = load_databricks_runs()
latest_dbx_df = dbx_df.drop_duplicates(subset=["job_name"], keep="first") if not dbx_df.empty else pd.DataFrame()
staggered_items = detect_staggered_pipelines(stagger_threshold, dbx_df)

bronze_df, bronze_v = read_delta_layer("bronze", "orders")
silver_df, silver_v = read_delta_layer("silver", "orders")
gold_df, gold_v = read_delta_layer("gold", "orders_summary")

# --- Executive KPI Row ---
k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Monitored Pipelines</div>
            <div class="kpi-value">{len(latest_dbx_df)}</div>
            <div class="kpi-delta-ok">Databricks + Local Lakehouse</div>
        </div>""",
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Staggered / SLA Lag</div>
            <div class="kpi-value">{len(staggered_items)}</div>
            <div class="{'kpi-delta-err' if staggered_items else 'kpi-delta-ok'}">{'Stagger detected' if staggered_items else 'Within SLA window'}</div>
        </div>""",
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Healthy Batches</div>
            <div class="kpi-value">{len(processed_files)}</div>
            <div class="kpi-delta-ok">Verified &amp; promoted</div>
        </div>""",
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Quarantined Files</div>
            <div class="kpi-value">{len(quarantine_files)}</div>
            <div class="{'kpi-delta-err' if quarantine_files else 'kpi-delta-ok'}">{'Blocked from Gold' if quarantine_files else 'Zero bad batches'}</div>
        </div>""",
        unsafe_allow_html=True,
    )
with k5:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">AI Incident Reports</div>
            <div class="kpi-value">{len(diagnosis_reports)}</div>
            <div class="{'kpi-delta-warn' if diagnosis_reports else 'kpi-delta-ok'}">{'Awaiting approval' if diagnosis_reports else 'All resolved'}</div>
        </div>""",
        unsafe_allow_html=True,
    )

st.write("")

# --- Visual Live Pipeline Topology ---
st.markdown("##### :material/account_tree: Live End-to-End Pipeline Topology")
t1, t2, t3, t4, t5 = st.columns(5)

inc_cls = "stage-node-err" if any(s["Stage"] == "INCOMING_QUEUE_BACKLOG" for s in staggered_items) else ("stage-node-warn" if incoming_files else "stage-node-ok")
with t1:
    st.markdown(
        f"""<div class="stage-node {inc_cls}">
            <div class="stage-title">1. STREAM INGESTION</div>
            <div class="stage-stat">{len(incoming_files)} Queued</div>
            <div class="stage-meta">{'STAGGERED' if inc_cls == 'stage-node-err' else 'Real-Time Watchdog'}</div>
        </div>""",
        unsafe_allow_html=True,
    )

q_cls = "stage-node-err" if diagnosis_reports else "stage-node-ok"
with t2:
    st.markdown(
        f"""<div class="stage-node {q_cls}">
            <div class="stage-title">2. AI TRIAGE GATE</div>
            <div class="stage-stat">{len(diagnosis_reports)} Incidents</div>
            <div class="stage-meta">{len(quarantine_files)} Quarantined Files</div>
        </div>""",
        unsafe_allow_html=True,
    )

with t3:
    st.markdown(
        f"""<div class="stage-node {'stage-node-ok' if bronze_v is not None else 'stage-node-idle'}">
            <div class="stage-title">3. BRONZE DELTA</div>
            <div class="stage-stat">{len(bronze_df) if bronze_v is not None else 0} Rows</div>
            <div class="stage-meta">{f'Delta v{bronze_v}' if bronze_v is not None else 'Not Built'}</div>
        </div>""",
        unsafe_allow_html=True,
    )

with t4:
    st.markdown(
        f"""<div class="stage-node {'stage-node-ok' if silver_v is not None else 'stage-node-idle'}">
            <div class="stage-title">4. SILVER DELTA</div>
            <div class="stage-stat">{len(silver_df) if silver_v is not None else 0} Clean Rows</div>
            <div class="stage-meta">{f'Delta v{silver_v}' if silver_v is not None else 'Not Built'}</div>
        </div>""",
        unsafe_allow_html=True,
    )

with t5:
    st.markdown(
        f"""<div class="stage-node {'stage-node-ok' if gold_v is not None else 'stage-node-idle'}">
            <div class="stage-title">5. GOLD DELTA KPI</div>
            <div class="stage-stat">{len(gold_df) if gold_v is not None else 0} KPI Rows</div>
            <div class="stage-meta">{f'Delta v{gold_v}' if gold_v is not None else 'Not Built'}</div>
        </div>""",
        unsafe_allow_html=True,
    )

st.divider()

# --- Operational Tabs ---
tab_dbx, tab_triage, tab_medallion, tab_gov, tab_skew, tab_explorer, tab_sql = st.tabs([
    ":material/monitoring: Databricks Pipelines Monitor",
    ":material/warning: Incident Triage & Remediation",
    ":material/precision_manufacturing: 3-Agent Delta Medallion Builder",
    ":material/shield_lock: PII Governance & Unity Catalog",
    ":material/speed: Stage Skew & Salting",
    ":material/table_chart: Lakehouse Table Explorer",
    ":material/terminal: Interactive DuckDB SQL",
])

with tab_dbx:
    if staggered_items:
        st.error(f'**Pipeline Staggering Alert ({len(staggered_items)} active):** Latency or execution duration exceeded thresholds.', icon=':material/schedule:')
        st.dataframe(pd.DataFrame(staggered_items), use_container_width=True, hide_index=True)
    st.markdown("#### Live Databricks Workflows & Lakeflow Pipeline Matrix")
    st.caption("Click **Sync Databricks Pipelines** in the sidebar to simulate or pull fresh workflow runs across all 5 pipelines.")
    if latest_dbx_df.empty:
        st.info("No Databricks pipeline runs synced yet. Click **Sync Databricks Pipelines** in the left sidebar.")
    else:
        display_df = latest_dbx_df[
            ["job_id", "job_name", "pipeline_type", "result_state", "termination_code", "duration_sec", "sla_sec", "is_staggered", "synced_at"]
        ].copy()
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        with st.expander("View Full Historical Run Log"):
            st.dataframe(dbx_df, use_container_width=True, hide_index=True)

with tab_triage:
    with st.expander("?? Self-Learning Episodic Memory (ChromaDB + Approval Ledger)", expanded=False):
        mem_df = MEMORY.get_ledger_df()
        if mem_df.empty:
            st.caption("No resolutions learned yet. Approve 'Auto-Heal Schema' or 'Approve & Retry' below to train the agent (3 approvals = autonomous policy).")
        else:
            st.dataframe(mem_df, use_container_width=True, hide_index=True)
    if not diagnosis_reports:
        st.success(
            "Zero active quarantined incidents. All lakehouse ingestion pipelines are operating normally.",
            icon=":material/check_circle:",
        )
    else:
        for report_path in diagnosis_reports[:25]:
            try:
                data = json.loads(report_path.read_text(encoding="utf-8"))
            except Exception:
                continue

            file_name = data.get("file", "unknown.parquet")
            parquet_path = QUARANTINE_DIR / file_name
            signature = data.get("signature", "UNKNOWN")
            issue = data.get("issue", "")
            ai_diag = data.get("ai_diagnosis", "")
            ts = data.get("timestamp", "")

            with st.container(border=True):
                c_info, c_actions = st.columns([4.2, 1])
                with c_info:
                    st.markdown(f"#### :material/description: `{file_name}` &nbsp;|&nbsp; Signature: `{signature}`")
                    st.caption(f"Detected: {ts} | Owner: Shyamsundar Mudavath (Senior Data Engineer | AI Engineer)")
                    st.warning(f"**Anomaly Detected:** {issue}", icon=":material/report_problem:")
                    st.info(f"**AI Root-Cause & Remediation:** {ai_diag}", icon=":material/smart_toy:")

                with c_actions:
                    st.write("")
                    if parquet_path.exists():
                        if "SCHEMA_DRIFT" in signature:
                            if st.button(
                                "Auto-Heal Schema",
                                key=f"heal_{report_path.name}",
                                icon=":material/healing:",
                                type="primary",
                                use_container_width=True,
                            ):
                                st.toast(heal_schema_drift(parquet_path, report_path), icon=":material/check_circle:")
                                st.rerun()
                        else:
                            if st.button(
                                "Approve & Retry",
                                key=f"retry_{report_path.name}",
                                icon=":material/replay:",
                                type="primary",
                                use_container_width=True,
                            ):
                                st.toast(approve_retry(parquet_path, report_path), icon=":material/check_circle:")
                                st.rerun()
                    else:
                        if st.button(
                            "Acknowledge Run",
                            key=f"ack_{report_path.name}",
                            icon=":material/check:",
                            type="primary",
                            use_container_width=True,
                        ):
                            report_path.unlink(missing_ok=True)
                            st.toast("Databricks incident acknowledged & cleared.", icon=":material/check_circle:")
                            st.rerun()

                    if st.button(
                        "Dismiss",
                        key=f"drop_{report_path.name}",
                        icon=":material/delete:",
                        use_container_width=True,
                    ):
                        parquet_path.unlink(missing_ok=True)
                        report_path.unlink(missing_ok=True)
                        st.rerun()

with tab_medallion:
    st.markdown("#### Autonomous Bronze → Silver → Gold Delta Lake Generator")
    st.caption("Upload a raw CSV/Parquet file or execute against the sample `orders_raw.csv` dataset.")

    uploaded = st.file_uploader("Upload Raw Source File (CSV or Parquet)", type=["csv", "parquet"], key="medallion_upload")
    c_m1, c_m2 = st.columns(2)
    with c_m1:
        entity_name = st.text_input("Entity / Table Name", value="orders")
        model_choice = st.selectbox("Local Ollama Reasoning Model", ["qwen2.5:3b", "qwen2.5:7b"], index=0, key="med_model")
    with c_m2:
        business_rules = st.text_area(
            "Silver Layer Data Quality & Cleansing Rules",
            value="Deduplicate by order_id. Trim whitespace and normalize region to UPPERCASE. Cast amount to DOUBLE (drop rows where amount is invalid or order_id is null).",
            height=95,
        )
    business_goal = st.text_input(
        "Gold Layer Business KPI Goal",
        value="Calculate total revenue, order count, and average order value grouped by region and status.",
    )

    if st.button("Execute 3-Agent Medallion Pipeline", icon=":material/play_arrow:", type="primary"):
        if uploaded is not None:
            src_path = RAW_DIR / uploaded.name
            src_path.write_bytes(uploaded.getvalue())
        else:
            src_path = RAW_DIR / "orders_raw.csv"
            if not src_path.exists():
                src_path.write_text(
                    "order_id,customer_id,region,amount,status,order_date\n"
                    "1001,C01, bangalore ,250.50,COMPLETED,2026-12-01\n"
                    "1001,C01, bangalore ,250.50,COMPLETED,2026-12-01\n"
                    "1002,C02,MUMBAI,bad_price,COMPLETED,2026-12-02\n"
                    "1003,C03,Delhi,499.00,COMPLETED,2026-12-02\n"
                    "1004,C01,Bangalore,150.00,CANCELLED,2026-12-03\n"
                    ",C04,Hyderabad,300.00,COMPLETED,2026-12-03\n",
                    encoding="utf-8",
                )

        with st.status("Orchestrating 3-Agent Delta Lake Pipeline...", expanded=True) as status_box:
            try:
                st.write("**Agent 1 (Profiler)** → **Agent 2 (Silver Curator)** → **Agent 3 (Gold Architect)**...")
                manifest = build_medallion_pipeline(
                    source_file=src_path,
                    lakehouse_root=LAKEHOUSE_DIR,
                    entity_name=entity_name.strip() or "orders",
                    business_rules=business_rules,
                    business_goal=business_goal,
                    model=model_choice,
                )
                status_box.update(label="Bronze → Silver → Gold Delta tables committed", state="complete")
                col_s1, col_s2 = st.columns(2)
                with col_s1:
                    st.markdown("**Generated Silver Transformation SQL**")
                    st.code(manifest["silver"]["silver_sql"], language="sql")
                with col_s2:
                    st.markdown("**Generated Gold Aggregation SQL**")
                    st.code(manifest["gold"]["gold_sql"], language="sql")
                st.markdown("**Gold Delta Table Preview**")
                st.dataframe(pd.DataFrame(manifest["gold"]["preview"]), use_container_width=True, hide_index=True)
            except Exception as exc:
                status_box.update(label="Pipeline Execution Failed", state="error")
                st.error(f"Medallion pipeline error: {exc}", icon=":material/error:")

with tab_gov:
    st.markdown("#### Automated PII Discovery & Unity Catalog Column Masking Agent")
    st.caption("Scans datasets for India DPDP / GDPR PII (Aadhaar, PAN, Email, Mobile, Credit Card), generates Databricks Unity Catalog masking DDL, and previews masked records via DuckDB.")

    gov_upload = st.file_uploader("Upload CSV or Parquet to Scan (or leave empty for sample customer PII dataset)", type=["csv", "parquet"], key="gov_upload")
    g1, g2, g3, g4 = st.columns(4)
    with g1:
        uc_catalog = st.text_input("Unity Catalog", value="prod_lakehouse")
    with g2:
        uc_schema = st.text_input("Schema", value="silver")
    with g3:
        uc_table = st.text_input("Target Table", value="customers")
    with g4:
        gov_model = st.selectbox("Ollama Model", ["qwen2.5:3b", "qwen2.5:7b"], index=0, key="gov_model")

    if st.button("Scan PII & Generate Unity Catalog DDL", icon=":material/security:", type="primary"):
        if gov_upload is not None:
            gov_target = RAW_DIR / gov_upload.name
            gov_target.write_bytes(gov_upload.getvalue())
        else:
            gov_target = RAW_DIR / "customers_pii_sample.csv"
            if not gov_target.exists():
                gov_target.write_text(
                    "customer_id,full_name,email,mobile_no,pan_number,aadhaar_no,city,account_tier\n"
                    "CUST1001,Aarav Sharma,aarav.sharma@example.com,+91-9876543210,ABCDE1234F,4321-8765-9012,Bengaluru,PLATINUM\n"
                    "CUST1002,Priya Nair,priya.nair@corp.in,9123456789,PQRSX9876K,9876-5432-1098,Mumbai,GOLD\n"
                    "CUST1003,Rohan Verma,rohan.v@domain.org,+91-9988776655,LMNOP4567Z,5566-7788-9900,Hyderabad,SILVER\n",
                    encoding="utf-8",
                )

        with st.spinner("Scanning columns for PII & synthesizing Unity Catalog masking policies..."):
            audit = run_governance_audit(
                target_path=gov_target,
                catalog=uc_catalog.strip() or "prod_lakehouse",
                schema=uc_schema.strip() or "silver",
                table_name=uc_table.strip() or "customers",
                model=gov_model,
            )
            (SAMPLES_DIR / "unity_catalog_masking.sql").write_text(audit["unity_catalog_ddl"], encoding="utf-8")
            (SAMPLES_DIR / "pii_governance_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

            st.info(f"**AI Compliance Assessment:** {audit['ai_compliance_summary']}", icon=":material/verified_user:")

            c_g1, c_g2 = st.columns([1.1, 1])
            with c_g1:
                st.markdown("**Detected PII & Sensitivity Classifications**")
                st.dataframe(pd.DataFrame(audit["column_classifications"]), use_container_width=True, hide_index=True)
                st.markdown("**Live Masked Analyst Preview (DuckDB)**")
                st.dataframe(pd.DataFrame(audit["masked_preview"]), use_container_width=True, hide_index=True)
            with c_g2:
                st.markdown("**Generated Databricks Unity Catalog Masking DDL**")
                st.code(audit["unity_catalog_ddl"], language="sql")
                st.download_button(
                    "Download Unity Catalog Masking Script (.sql)",
                    data=audit["unity_catalog_ddl"],
                    file_name=f"mask_{uc_table.strip() or 'customers'}.sql",
                    mime="text/plain",
                    icon=":material/download:",
                    use_container_width=True,
                )

with tab_skew:
    st.markdown("#### Spark Stage Staggering, Data Skew & Key-Salting Diagnostics")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Analyze Multi-Stage Telemetry", icon=":material/analytics:", type="primary", use_container_width=True):
            pq = DATA_DIR / "spark_stage_tasks.parquet"
            generate_sample_stage_tasks(pq)
            st.dataframe(analyze_stages_with_duckdb(pq), use_container_width=True, hide_index=True)
    with c2:
        if st.button("Run Live Key-Salting Benchmark", icon=":material/bolt:", use_container_width=True):
            bdf = pd.concat([run_local_stage_benchmark(False), run_local_stage_benchmark(True)], ignore_index=True)
            st.bar_chart(bdf.pivot(index="task_partition_id", columns="mode", values="duration_sec"))
            st.dataframe(bdf, use_container_width=True, hide_index=True)

with tab_explorer:
    l1, l2, l3, l4 = st.tabs([
        ":material/workspace_premium: Gold Delta (orders_summary)",
        ":material/verified: Silver Delta (orders)",
        ":material/inventory_2: Bronze Delta (orders)",
        ":material/check_circle: Processed Stream Parquet",
    ])
    with l1:
        st.dataframe(gold_df, use_container_width=True, hide_index=True) if not gold_df.empty else st.info("No Gold Delta data built yet.")
    with l2:
        st.dataframe(silver_df, use_container_width=True, hide_index=True) if not silver_df.empty else st.info("No Silver Delta data built yet.")
    with l3:
        st.dataframe(bronze_df, use_container_width=True, hide_index=True) if not bronze_df.empty else st.info("No Bronze Delta data built yet.")
    with l4:
        df_ok = query_parquet_glob("processed/*.parquet")
        st.dataframe(df_ok, use_container_width=True, hide_index=True) if not df_ok.empty else st.info("No processed stream Parquet batches yet.")

with tab_sql:
    st.caption("Execute read-only DuckDB SQL directly against local Parquet, Databricks run logs (`databricks_runs.parquet`), or Delta Lake files.")
    default_sql = (
        "SELECT job_name, pipeline_type, result_state, termination_code, duration_sec, sla_sec, is_staggered\n"
        "FROM 'databricks_runs.parquet'\n"
        "ORDER BY synced_at DESC"
    )
    user_sql = st.text_area("DuckDB SQL Editor", value=default_sql, height=130)
    if st.button("Execute Query", icon=":material/play_arrow:", type="primary"):
        try:
            st.dataframe(run_readonly_duckdb(user_sql), use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error(f"Query failed: {exc}", icon=":material/error:")

st.divider()
st.caption("© 2026 Shyamsundar Mudavath | Senior Data Engineer | AI Engineer — Agentic Lakehouse Control Plane")

if auto_refresh:
    time.sleep(3)
    st.rerun()
