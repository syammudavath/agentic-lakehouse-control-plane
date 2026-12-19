from pathlib import Path
import duckdb
import pytest

from tools.duckdb_tools import lake_schema, lake_select, list_lake_tables

@pytest.fixture
def sample_lake(tmp_path: Path) -> Path:
    pq_file = tmp_path / "runs.parquet"
    duckdb.sql(f"""
        COPY (
            SELECT 1 AS job_id, 'etl_sales' AS job_name, 'FAILED' AS status, 'TIMEOUT' AS code, 3600 AS duration_sec
            UNION ALL
            SELECT 2 AS job_id, 'etl_users' AS job_name, 'SUCCEEDED' AS status, 'NONE' AS code, 120 AS duration_sec
        ) TO '{pq_file.as_posix()}' (FORMAT PARQUET)
    """)
    return tmp_path

def test_list_lake_tables(sample_lake: Path):
    res = list_lake_tables(sample_lake)
    assert len(res["files"]) == 1
    assert res["files"][0]["file"] == "runs.parquet"

def test_lake_schema(sample_lake: Path):
    res = lake_schema(sample_lake, "runs.parquet")
    assert res["row_count"] == 2
    col_names = [c["name"] for c in res["columns"]]
    assert col_names == ["job_id", "job_name", "status", "code", "duration_sec"]

def test_lake_select_valid_query(sample_lake: Path):
    res = lake_select(sample_lake, "SELECT job_name, code FROM 'runs.parquet' WHERE status = 'FAILED'")
    assert res["row_count_returned"] == 1
    assert res["rows"][0] == {"job_name": "etl_sales", "code": "TIMEOUT"}

def test_lake_select_blocks_writes_and_traversal(sample_lake: Path):
    with pytest.raises(ValueError):
        lake_select(sample_lake, "DROP TABLE runs")
    with pytest.raises(ValueError):
        lake_select(sample_lake, "SELECT * FROM '../outside.parquet'")
