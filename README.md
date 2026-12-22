# Agentic Lakehouse & Real-Time Pipeline Control Plane

**Architected & Built by Shyamsundar Mudavath** | *Senior Data Engineer | AI Engineer*

A 100% local, zero-cloud-cost **Agentic DataOps & Lakehouse Control Plane** combining deterministic SQL/schema guardrails (**DuckDB** & **Delta Lake**), local LLM root-cause diagnosis (**Ollama `qwen2.5`**), vector runbook memory (**ChromaDB**), and a human-in-the-loop operations console (**Streamlit**).

## System Architecture

```mermaid
flowchart TB
    S1["simulate_stream.py"] --> W1["watchdog_agent.py"] --> W2{"DuckDB Gatekeeper"}
    W2 -- "Healthy" --> P_TBL[("data/processed/")]
    W2 -- "Anomaly" --> Q1[("data/quarantine/")]
    S2["databricks_sync.py (5 Pipelines)"] --> Q1 & UI["Streamlit Control Plane (dashboard.py)"]
    Q1 --> AI1["Ollama LLM (qwen2.5)"] <--> RAG[("ChromaDB RAG")]
    AI1 --> UI
    UI -- "Auto-Heal / Retry" --> P_TBL
    S3["Raw CSV/Parquet"] --> M1["Agent 1: Profiler"] --> B_TBL[("Bronze Delta")]
    B_TBL --> M2["Agent 2: Silver Curator"] --> S_TBL[("Silver Delta")]
    S_TBL --> M3["Agent 3: Gold Architect"] --> G_TBL[("Gold Delta KPI")]
    P_TBL & B_TBL & S_TBL & G_TBL --> UI
```

## Core Modules
- **`dashboard.py`** — Control Plane UI with live pipeline topology, stagger alerts, remediation, and DuckDB SQL editor
- **`watchdog_agent.py`** — Real-time file watcher with DuckDB schema/SLA guardrails and signature-cached Ollama triage
- **`medallion_agents.py`** — 3-Agent Delta Lake orchestrator (`Bronze -> Silver -> Gold`) with self-healing SQL
- **`databricks_sync.py`** — Databricks Jobs API & 5-pipeline workspace telemetry sync
- **`main.py`** — Skill-routed CLI copilot with read-only DuckDB tools (`tools/duckdb_tools.py`) and ChromaDB memory

- **stage_skew_analyzer.py** — Spark stage straggler, data skew (MAX/MEDIAN), shuffle spill, and GC pause analyzer with guardrailed AI tuning
- **governance_agent.py** — Automated India DPDP / GDPR PII scanner and Databricks Unity Catalog column-masking DDL generator

## Sample Gold Delta Output (`orders_summary`)
| region | status | order_count | total_revenue | avg_order_value |
| :--- | :--- | :---: | :---: | :---: |
| DELHI | COMPLETED | 1 | 499.0 | 499.0 |
| HYDERABAD | COMPLETED | 1 | 300.0 | 300.0 |
| BANGALORE | COMPLETED | 1 | 250.5 | 250.5 |

* Lineage & SQL Manifest: [`samples/orders_medallion_manifest.json`](samples/orders_medallion_manifest.json)
* AI Diagnosis JSON: [`samples/sample_ai_diagnosis.json`](samples/sample_ai_diagnosis.json)

## Live Control Plane Screenshots
![Executive Control Plane](assets/dashboard_overview.png)
![Stagger Detection & Workflows Matrix](assets/stagger_matrix.png)
![Historical Run Log](assets/historical_logs.png)

