import json
import os
import re
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd
from deltalake import DeltaTable, write_deltalake

OWNER = "Shyamsundar Mudavath | Senior Data Engineer | AI Engineer"

class LocalOllamaClient:
    def __init__(self, url: str = "http://localhost:11434", model: str = "qwen2.5:3b", timeout: int = 300):
        self.url = url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def ask_json(self, system_prompt: str, user_prompt: str) -> dict:
        payload = {
            "model": self.model,
            "format": "json",
            "stream": False,
            "options": {
                "temperature": 0.1,
                "num_ctx": 4096,
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        req = urllib.request.Request(
            f"{self.url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return json.loads(body["message"]["content"])
        except urllib.error.HTTPError as exc:
            err_detail = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"Ollama HTTP {exc.code} ({self.model}): {err_detail}") from exc

def _clean_sql(sql: str, expected_table: str) -> str:
    sql = re.sub(r"^```(?:sql)?\s*|\s*```$", "", sql.strip(), flags=re.IGNORECASE).strip()
    sql = sql.rstrip(";")
    sql = re.sub(
        r"TRY_CAST\(([^,]+),\s*'([^']+)'\)",
        r"TRY_CAST(\1 AS \2)",
        sql,
        flags=re.IGNORECASE,
    )
    sql = re.sub(
        r"\bFROM\b\s+.*?(?=\s+(?:WHERE|GROUP\s+BY|HAVING|QUALIFY|ORDER\s+BY|LIMIT)\b|$)",
        f"FROM {expected_table}",
        sql,
        count=1,
        flags=re.IGNORECASE | re.DOTALL,
    )
    return sql

def _normalize_df_for_delta(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure datetime columns are timezone-aware UTC so Delta Lake never rejects TimestampWithoutTimezone."""
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            if out[col].dt.tz is None:
                out[col] = out[col].dt.tz_localize("UTC")
            else:
                out[col] = out[col].dt.tz_convert("UTC")
    return out

class ProfilerBronzeAgent:
    """Agent 1: Profiles raw source data and lands immutable Bronze Delta table."""

    def run(self, source_file: Path, bronze_path: Path) -> dict:
        con = duckdb.connect(":memory:")
        try:
            src = source_file.as_posix()
            df = con.execute(
                f"SELECT *, CURRENT_TIMESTAMP AS _ingested_at, '{source_file.name}' AS _source_file FROM '{src}'"
            ).df()
            schema_info = con.execute(f"DESCRIBE SELECT * FROM '{src}'").fetchall()
        finally:
            con.close()

        df = _normalize_df_for_delta(df)
        bronze_path.mkdir(parents=True, exist_ok=True)
        write_deltalake(str(bronze_path), df, mode="overwrite", schema_mode="overwrite")
        dt = DeltaTable(str(bronze_path))

        sample_json = df.drop(columns=["_ingested_at", "_source_file"]).head(3).to_json(
            orient="records", date_format="iso"
        )
        return {
            "row_count": len(df),
            "delta_version": dt.version(),
            "columns": [
                {
                    "name": col,
                    "raw_type": dtype,
                    "null_count": int(df[col].isna().sum()),
                    "distinct_count": int(df[col].nunique(dropna=True)),
                }
                for col, dtype, *_ in schema_info
            ],
            "sample_rows": json.loads(sample_json),
        }

class SilverCuratorAgent:
    """Agent 2: Generates, validates & self-heals Silver cleansing SQL into a Silver Delta table."""

    def __init__(self, llm: LocalOllamaClient):
        self.llm = llm

    def run(self, profile: dict, business_rules: str, bronze_path: Path, silver_path: Path) -> dict:
        sys_prompt = (
            "You are a Senior Data Engineer writing a DuckDB SELECT query for the SILVER layer.\n"
            "CRITICAL: You MUST preserve ALL columns from `bronze_table` (such as customer_id, status, order_date, etc.) in your SELECT output, plus `_ingested_at` and `_source_file`.\n"
            "Use this SQL structure:\n"
            "SELECT\n"
            "  TRY_CAST(TRIM(CAST(order_id AS VARCHAR)) AS BIGINT) AS order_id,\n"
            "  TRIM(CAST(customer_id AS VARCHAR)) AS customer_id,\n"
            "  UPPER(TRIM(region)) AS region,\n"
            "  TRY_CAST(TRIM(CAST(amount AS VARCHAR)) AS DOUBLE) AS amount,\n"
            "  UPPER(TRIM(status)) AS status,\n"
            "  TRY_CAST(TRIM(CAST(order_date AS VARCHAR)) AS DATE) AS order_date,\n"
            "  _ingested_at,\n"
            "  _source_file\n"
            "FROM bronze_table\n"
            "WHERE order_id IS NOT NULL AND TRY_CAST(TRIM(CAST(amount AS VARCHAR)) AS DOUBLE) IS NOT NULL\n"
            "QUALIFY ROW_NUMBER() OVER (PARTITION BY order_id ORDER BY _ingested_at DESC) = 1\n\n"
            "Adapt the columns to match `bronze_table` and the Business Rules. Always select `FROM bronze_table`.\n"
            'Return strictly JSON: {"silver_sql": "SELECT ...", "data_quality_rules_applied": ["rule1", "rule2"]}'
        )
        user_prompt = (
            f"Table `bronze_table` Profile:\n{json.dumps(profile, indent=2)}\n\n"
            f"Business Rules:\n{business_rules}"
        )

        bronze_arrow = DeltaTable(str(bronze_path)).to_pyarrow_table(engine="datafusion")
        last_error = ""
        silver_sql = ""
        rules_applied = []

        for attempt in range(3):
            prompt = (
                user_prompt
                if not last_error
                else f"{user_prompt}\n\nYour previous SQL failed in DuckDB with:\n{last_error}\nFix the SQL query reading FROM bronze_table."
            )
            plan = self.llm.ask_json(sys_prompt, prompt)
            silver_sql = _clean_sql(plan["silver_sql"], "bronze_table")
            rules_applied = plan.get("data_quality_rules_applied", [])

            con = duckdb.connect(":memory:")
            try:
                con.register("bronze_table", bronze_arrow)
                silver_df = con.execute(silver_sql).df()
                break
            except Exception as exc:
                last_error = str(exc)
                if attempt == 2:
                    raise
            finally:
                con.close()

        silver_df = _normalize_df_for_delta(silver_df)
        silver_path.mkdir(parents=True, exist_ok=True)
        write_deltalake(str(silver_path), silver_df, mode="overwrite", schema_mode="overwrite")
        dt = DeltaTable(str(silver_path))

        return {
            "silver_sql": silver_sql,
            "rules_applied": rules_applied,
            "row_count": len(silver_df),
            "rows_removed": profile["row_count"] - len(silver_df),
            "delta_version": dt.version(),
        }

class GoldArchitectAgent:
    """Agent 3: Designs, validates & builds business-ready Gold KPI aggregations into a Gold Delta table."""

    def __init__(self, llm: LocalOllamaClient):
        self.llm = llm

    def run(self, silver_path: Path, business_goal: str, gold_path: Path) -> dict:
        silver_arrow = DeltaTable(str(silver_path)).to_pyarrow_table(engine="datafusion")
        con = duckdb.connect(":memory:")
        try:
            con.register("silver_table", silver_arrow)
            silver_cols = con.execute("DESCRIBE SELECT * FROM silver_table").fetchall()
            sample = json.loads(
                con.execute("SELECT * FROM silver_table LIMIT 3").df().to_json(orient="records", date_format="iso")
            )
        finally:
            con.close()

        sys_prompt = (
            "You are a Principal Data Architect building the GOLD layer of a Delta Lake medallion pipeline.\n"
            "Write a single valid DuckDB SELECT query reading strictly `FROM silver_table` that produces clean business KPIs/aggregations.\n"
            "Example structure:\n"
            "SELECT region, status, COUNT(*) AS order_count, SUM(amount) AS total_revenue, AVG(amount) AS avg_order_value\n"
            "FROM silver_table\n"
            "GROUP BY region, status\n\n"
            "Do NOT include `_ingested_at` or `_source_file` in Gold.\n"
            'Return strictly JSON: {"gold_table_description": "string", "gold_sql": "SELECT ... FROM silver_table ..."}'
        )
        user_prompt = (
            f"Table `silver_table` Columns: {[(c[0], c[1]) for c in silver_cols]}\n"
            f"Sample Silver Rows: {json.dumps(sample)}\n"
            f"Business Goal: {business_goal}"
        )

        last_error = ""
        gold_sql = ""
        desc = ""

        for attempt in range(3):
            prompt = (
                user_prompt
                if not last_error
                else f"{user_prompt}\n\nYour previous SQL failed in DuckDB with:\n{last_error}\nFix the SQL query reading FROM silver_table."
            )
            plan = self.llm.ask_json(sys_prompt, prompt)
            gold_sql = _clean_sql(plan["gold_sql"], "silver_table")
            desc = plan.get("gold_table_description", "")

            con = duckdb.connect(":memory:")
            try:
                con.register("silver_table", silver_arrow)
                gold_df = con.execute(gold_sql).df()
                break
            except Exception as exc:
                last_error = str(exc)
                if attempt == 2:
                    raise
            finally:
                con.close()

        gold_df = _normalize_df_for_delta(gold_df)
        gold_path.mkdir(parents=True, exist_ok=True)
        write_deltalake(str(gold_path), gold_df, mode="overwrite", schema_mode="overwrite")
        dt = DeltaTable(str(gold_path))

        return {
            "description": desc,
            "gold_sql": gold_sql,
            "row_count": len(gold_df),
            "delta_version": dt.version(),
            "preview": json.loads(gold_df.head(10).to_json(orient="records", date_format="iso")),
        }

def build_medallion_pipeline(
    source_file: Path,
    lakehouse_root: Path,
    entity_name: str,
    business_rules: str,
    business_goal: str,
    model: str = "qwen2.5:3b",
) -> dict:
    llm = LocalOllamaClient(model=model)
    bronze_dir = lakehouse_root / "bronze" / entity_name
    silver_dir = lakehouse_root / "silver" / entity_name
    gold_dir = lakehouse_root / "gold" / f"{entity_name}_summary"

    print(f"\n=== 3-Agent Medallion Pipeline ({model}) | Architect: {OWNER} ===")
    print(f"[Agent 1: Profiler -> Bronze] Ingesting {source_file.name}...")
    bronze_res = ProfilerBronzeAgent().run(source_file, bronze_dir)
    print(f"  -> Bronze Delta written ({bronze_res['row_count']} rows, v{bronze_res['delta_version']})")

    print("[Agent 2: Curator -> Silver] Generating cleansing & deduplication SQL...")
    silver_res = SilverCuratorAgent(llm).run(bronze_res, business_rules, bronze_dir, silver_dir)
    print(f"  -> Silver Delta written ({silver_res['row_count']} clean rows, removed {silver_res['rows_removed']} bad/dup rows)")

    print("[Agent 3: Architect -> Gold] Designing business KPI aggregations...")
    gold_res = GoldArchitectAgent(llm).run(silver_dir, business_goal, gold_dir)
    print(f"  -> Gold Delta written ({gold_res['row_count']} KPI rows, v{gold_res['delta_version']})")

    manifest = {
        "architect": OWNER,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "entity": entity_name,
        "paths": {
            "bronze": str(bronze_dir),
            "silver": str(silver_dir),
            "gold": str(gold_dir),
        },
        "bronze": bronze_res,
        "silver": silver_res,
        "gold": gold_res,
    }
    manifest_path = lakehouse_root / f"{entity_name}_medallion_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[DONE] Lineage & SQL Manifest saved to: {manifest_path}")
    return manifest

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    raw_dir = root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    sample_csv = raw_dir / "orders_raw.csv"
    sample_csv.write_text(
        "order_id,customer_id,region,amount,status,order_date\n"
        "1001,C01, bangalore ,250.50,COMPLETED,2026-12-01\n"
        "1001,C01, bangalore ,250.50,COMPLETED,2026-12-01\n"
        "1002,C02,MUMBAI,bad_price,COMPLETED,2026-12-02\n"
        "1003,C03,Delhi,499.00,COMPLETED,2026-12-02\n"
        "1004,C01,Bangalore,150.00,CANCELLED,2026-12-03\n"
        ",C04,Hyderabad,300.00,COMPLETED,2026-12-03\n",
        encoding="utf-8",
    )

    model_name = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
    result = build_medallion_pipeline(
        source_file=sample_csv,
        lakehouse_root=root / "lakehouse_delta",
        entity_name="orders",
        business_rules="Deduplicate by order_id. Trim whitespace and normalize region to UPPERCASE. Cast amount to DOUBLE (drop rows where amount is invalid or order_id is null).",
        business_goal="Calculate total revenue, completed order count, and average order value grouped by region and status.",
        model=model_name,
    )
    print("\n--- Generated Silver SQL ---")
    print(result["silver"]["silver_sql"])
    print("\n--- Generated Gold SQL ---")
    print(result["gold"]["gold_sql"])
    print("\n--- Gold Delta Table Output ---")
    print(pd.DataFrame(result["gold"]["preview"]))
