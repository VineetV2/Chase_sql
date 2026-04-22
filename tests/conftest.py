"""Shared fixtures for CHASE-SQL tests."""

import json
import sqlite3
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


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


@pytest.fixture
def mock_llm():
    """Create a mock LLM that returns configurable responses."""
    llm = MagicMock()
    llm.generate = MagicMock(return_value="SELECT 1")
    return llm


@pytest.fixture
def sample_config():
    """Minimal config for testing."""
    return {
        "generation_model": "gemini-1.5-pro",
        "temperature": 0.8,
        "num_candidates_per_strategy": 2,
        "query_fixer_max_attempts": 3,
        "selector_mode": "zeroshot_gemini",
        "lsh_top_k": 5,
        "lsh_num_perm": 128,
        "lsh_rerank_embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "preprocessed_dir": "/tmp/chase_sql_test",
        "cache_dir": "/tmp/chase_sql_cache",
    }


@pytest.fixture
def linked_schema():
    """Sample linked schema string."""
    return """Table: departments
  - dept_id (number) (PK) -- department id | Examples: [1, 2, 3]
  - name (text) -- department name | Examples: ['Engineering', 'Sales', 'HR']
  - location (text) -- office location | Examples: ['NYC', 'SF']

Table: employees
  - emp_id (number) (PK) -- employee id | Examples: [1, 2, 3]
  - name (text) -- employee name | Examples: ['Alice', 'Bob', 'Charlie']
  - dept_id (number) -- department id | Examples: [1, 2, 3]
  - salary (real) -- annual salary | Examples: [90000.0, 80000.0, 95000.0]

Foreign Keys:
  FK: employees.dept_id -> departments.dept_id"""
