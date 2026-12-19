---
name: sql
description: Inspect SQLite schema or execute an explicitly supplied read-only SELECT query.
---
# SQL skill
Use `sql_schema` for tables/columns and `sql_select` only when the user explicitly provides a SELECT/WITH query. Never invent tables. Never generate and execute SQL autonomously. SQL database must be configured in `SQLITE_DB`.
