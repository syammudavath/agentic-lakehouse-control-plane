import re
from pathlib import Path
import duckdb

_FORBIDDEN_SQL = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|COPY|EXPORT|IMPORT|ATTACH|DETACH|INSTALL|LOAD)\b",
    re.IGNORECASE,
)

def _safe_data_dir(data_dir: str | Path) -> Path:
    base = Path(data_dir).resolve()
    if not base.exists() or not base.is_dir():
        raise ValueError(f"DATA_DIR does not exist: {base}")
    return base

def _validate_paths_in_sql(sql: str, base: Path) -> None:
    quoted_strings = re.findall(r"'([^']+)'", sql)
    for raw in quoted_strings:
        if any(ext in raw.lower() for ext in (".parquet", ".csv", ".json", ".ndjson", "/", "\\")):
            clean = raw.replace("*", "placeholder")
            target = (base / clean).resolve() if not Path(clean).is_absolute() else Path(clean).resolve()
            try:
                target.relative_to(base)
            except ValueError as exc:
                raise ValueError(f"Path '{raw}' is outside DATA_DIR ({base})") from exc

def list_lake_tables(data_dir: str | Path) -> dict:
    base = _safe_data_dir(data_dir)
    files = []
    delta_tables = []

    for p in base.rglob("*"):
        if p.is_dir() and (p / "_delta_log").is_dir():
            rel = p.relative_to(base).as_posix()
            delta_tables.append({
                "delta_table": rel,
                "query_example": f"SELECT * FROM delta_scan('{rel}') LIMIT 10",
            })
        elif p.is_file() and p.suffix.lower() in {".parquet", ".csv", ".json", ".ndjson"}:
            if "_delta_log" in p.parts:
                continue
            rel = p.relative_to(base).as_posix()
            files.append({
                "file": rel,
                "format": p.suffix.lower().lstrip("."),
                "size_kb": round(p.stat().st_size / 1024, 2),
                "query_example": f"SELECT * FROM '{rel}' LIMIT 10",
            })

    return {
        "data_dir": str(base),
        "delta_tables": delta_tables,
        "files": files,
    }

def lake_schema(data_dir: str | Path, target: str) -> dict:
    base = _safe_data_dir(data_dir)
    rel = target.strip().strip("'\"")
    full_path = (base / rel).resolve()
    try:
        full_path.relative_to(base)
    except ValueError as exc:
        raise ValueError("Target path is outside DATA_DIR") from exc

    if not full_path.exists():
        raise FileNotFoundError(f"File or Delta table not found in DATA_DIR: {rel}")

    con = duckdb.connect(database=":memory:")
    try:
        con.execute(f"SET file_search_path = '{base.as_posix()}';")
        is_delta = full_path.is_dir() and (full_path / "_delta_log").is_dir()
        source_expr = f"delta_scan('{rel}')" if is_delta else f"'{rel}'"

        cols = con.execute(f"DESCRIBE SELECT * FROM {source_expr}").fetchall()
        row_count = con.execute(f"SELECT COUNT(*) FROM {source_expr}").fetchone()[0]

        return {
            "target": rel,
            "type": "delta" if is_delta else full_path.suffix.lstrip("."),
            "row_count": row_count,
            "columns": [
                {"name": c[0], "type": c[1], "nullable": c[2]}
                for c in cols
            ],
        }
    finally:
        con.close()

def lake_select(data_dir: str | Path, sql: str, max_rows: int = 100) -> dict:
    base = _safe_data_dir(data_dir)
    clean_sql = sql.strip().rstrip(";")

    if not re.match(r"^(SELECT|WITH|DESCRIBE|SUMMARIZE)\b", clean_sql, re.IGNORECASE):
        raise ValueError("Only read-only SELECT, WITH, DESCRIBE, or SUMMARIZE queries are allowed.")
    if _FORBIDDEN_SQL.search(clean_sql):
        raise ValueError("Query contains forbidden write or system keywords.")

    _validate_paths_in_sql(clean_sql, base)

    con = duckdb.connect(database=":memory:")
    try:
        con.execute(f"SET file_search_path = '{base.as_posix()}';")
        if "delta_scan" in clean_sql.lower():
            con.execute("INSTALL delta; LOAD delta;")

        wrapped_sql = (
            clean_sql
            if re.match(r"^(DESCRIBE|SUMMARIZE)\b", clean_sql, re.IGNORECASE)
            else f"SELECT * FROM ({clean_sql}) AS _q LIMIT {max_rows}"
        )
        rel = con.execute(wrapped_sql)
        col_names = [desc[0] for desc in rel.description]
        rows = [dict(zip(col_names, row)) for row in rel.fetchall()]

        return {
            "query": clean_sql,
            "row_count_returned": len(rows),
            "rows": rows,
        }
    finally:
        con.close()
