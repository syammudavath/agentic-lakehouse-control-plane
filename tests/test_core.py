from pathlib import Path
import sqlite3
import pytest
from core.skill_registry import SkillRegistry
from core.validator import validate_selection, verified_citations
from tools.files import safe_path, profile_file
from tools.sqlite_tools import schema, select

ROOT = Path(__file__).resolve().parents[1]

def test_discovery():
    skills = SkillRegistry(ROOT / 'skills').discover()
    assert {'sql', 'python', 'rag', 'data_modeling'} <= set(skills)

def test_selection_rejects_unknown_tool():
    with pytest.raises(ValueError):
        validate_selection({'skill': 'sql', 'tool': 'shell', 'argument': ''}, {'sql': {}})

def test_citations():
    sources = [{'id': 'doc.txt#0'}]
    assert verified_citations('Fact [source:doc.txt#0]', sources)
    assert not verified_citations('Fact [source:fake]', sources)

def test_safe_file_and_profile(tmp_path):
    (tmp_path / 'sample.csv').write_text('a,b\n1,2\n3,\n')
    result = profile_file(tmp_path, 'sample.csv')
    assert result['sampled_rows'] == 2
    assert result['columns'][1]['nulls_in_sample'] == 1
    with pytest.raises(ValueError):
        safe_path(tmp_path, '../secret.csv', {'.csv'})

def test_readonly_sql(tmp_path):
    db = tmp_path / 'test.db'
    con = sqlite3.connect(db)
    con.execute('CREATE TABLE orders (id INTEGER PRIMARY KEY, amount REAL)')
    con.execute('INSERT INTO orders VALUES (1, 12.5)')
    con.commit()
    con.close()
    assert 'orders' in schema(db, tmp_path)
    assert select(db, tmp_path, 'SELECT amount FROM orders')['rows'] == [[12.5]]
    with pytest.raises(ValueError):
        select(db, tmp_path, 'DELETE FROM orders')
