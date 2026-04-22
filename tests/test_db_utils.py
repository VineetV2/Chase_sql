"""Tests for src/db_utils.py."""

import json
import sqlite3
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.db_utils import execute_sql, get_schema, get_sample_values, serialize_schema


@pytest.fixture
def sample_db(tmp_path):
    """Create a temporary SQLite database with 2 tables and a FK."""
    db_path = str(tmp_path / "test.sqlite")
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE departments (
            dept_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            location TEXT
        )
    """)
    cursor.execute("""
        CREATE TABLE employees (
            emp_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            dept_id INTEGER,
            salary REAL,
            FOREIGN KEY (dept_id) REFERENCES departments(dept_id)
        )
    """)

    cursor.executemany(
        "INSERT INTO departments VALUES (?, ?, ?)",
        [(1, "Engineering", "NYC"), (2, "Sales", "SF"), (3, "HR", "NYC")],
    )
    cursor.executemany(
        "INSERT INTO employees VALUES (?, ?, ?, ?)",
        [
            (1, "Alice", 1, 90000),
            (2, "Bob", 2, 80000),
            (3, "Charlie", 1, 95000),
            (4, "Diana", 3, 70000),
        ],
    )

    conn.commit()
    conn.close()
    return db_path


@pytest.fixture
def tables_json(tmp_path, sample_db):
    """Create a minimal BIRD-format tables.json."""
    data = [
        {
            "db_id": "test",
            "table_names_original": ["departments", "employees"],
            "column_names_original": [
                [-1, "*"],
                [0, "dept_id"],
                [0, "name"],
                [0, "location"],
                [1, "emp_id"],
                [1, "name"],
                [1, "dept_id"],
                [1, "salary"],
            ],
            "column_names": [
                [-1, "*"],
                [0, "department id"],
                [0, "department name"],
                [0, "office location"],
                [1, "employee id"],
                [1, "employee name"],
                [1, "department id"],
                [1, "annual salary"],
            ],
            "column_types": [
                "text", "number", "text", "text",
                "number", "text", "number", "real",
            ],
            "primary_keys": [1, 4],
            "foreign_keys": [[6, 1]],
        }
    ]
    path = str(tmp_path / "tables.json")
    with open(path, "w") as f:
        json.dump(data, f)
    return path


def test_valid_sql_returns_results(sample_db):
    rows, err = execute_sql(sample_db, "SELECT name FROM departments")
    assert err is None
    assert len(rows) == 3
    assert ("Engineering",) in rows


def test_syntax_error_returns_error(sample_db):
    rows, err = execute_sql(sample_db, "SELEC name FROM departments")
    assert rows is None
    assert err is not None
    assert len(err) > 0


def test_empty_result(sample_db):
    rows, err = execute_sql(
        sample_db, "SELECT name FROM departments WHERE dept_id = 999"
    )
    assert err is None
    assert rows == []


def test_timeout_enforced(sample_db):
    # Use a recursive CTE that takes a long time
    slow_sql = """
    WITH RECURSIVE cnt(x) AS (
        SELECT 1
        UNION ALL
        SELECT x+1 FROM cnt WHERE x < 100000000
    )
    SELECT COUNT(*) FROM cnt
    """
    rows, err = execute_sql(sample_db, slow_sql, timeout=1)
    assert rows is None
    assert "timed out" in err.lower() or err is not None


def test_get_schema(sample_db):
    schema = get_schema(sample_db)
    assert "departments" in schema
    assert "employees" in schema
    assert "dept_id" in schema["departments"]
    assert "name" in schema["departments"]
    assert "salary" in schema["employees"]


def test_get_sample_values(sample_db):
    values = get_sample_values(sample_db, "departments", "name", n=3)
    assert len(values) <= 3
    assert all(isinstance(v, str) for v in values)


def test_serialize_schema(sample_db, tables_json):
    schema_str = serialize_schema(sample_db, tables_json)
    assert "departments" in schema_str
    assert "employees" in schema_str
    assert "(PK)" in schema_str
    assert "FK:" in schema_str
