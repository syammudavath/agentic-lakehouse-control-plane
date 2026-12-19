import sqlite3
from pathlib import Path
import re


def connect_readonly(db, data_dir):
    if not db:
        raise ValueError('Set SQLITE_DB to a SQLite file inside DATA_DIR')
    root = Path(data_dir).resolve()
    path = Path(db).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError('SQLite database must exist inside DATA_DIR')
    connection = sqlite3.connect(f'file:{path.as_posix()}?mode=ro', uri=True, timeout=5)
    connection.execute('PRAGMA query_only = ON')
    connection.set_progress_handler(lambda: 1, 200000)
    return connection


def schema(db, data_dir):
    with connect_readonly(db, data_dir) as con:
        tables = con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name").fetchall()
        return {name: [{'name': col[1], 'type': col[2], 'primary_key': bool(col[5])}
                       for col in con.execute(f'PRAGMA table_info("{name.replace(chr(34), chr(34)*2)}")')]
                for (name,) in tables}


def select(db, data_dir, query):
    query = query.strip()
    if not re.match(r'^(SELECT|WITH)\b', query, re.I) or ';' in query or '--' in query or '/*' in query:
        raise ValueError('Only one read-only SELECT/WITH statement is allowed')
    with connect_readonly(db, data_dir) as con:
        cursor = con.execute(query)
        if cursor.description is None:
            raise ValueError('Query did not return rows')
        columns = [col[0] for col in cursor.description]
        rows = cursor.fetchmany(101)
        return {'columns': columns, 'rows': [list(row) for row in rows[:100]], 'truncated': len(rows) > 100}
