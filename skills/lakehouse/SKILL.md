---
name: lakehouse
description: List local Parquet, CSV, JSON, and Delta Lake tables, inspect their schemas, and run read-only DuckDB SQL queries.
---

# Lakehouse & DuckDB Rules
- Use `lake_list` with an empty argument when the user asks to list available local data lake files or Delta tables.
- Use `lake_schema` with the exact relative filename or Delta folder when the user asks for columns, data types, or row counts.
- Use `lake_select` with a read-only DuckDB `SELECT` query (e.g., `SELECT * FROM 'sample_runs.parquet' LIMIT 10` or `SELECT * FROM delta_scan('my_delta_table')`).
- Report exact column names, types, and query values returned by the tool without inventing unverified rows.
