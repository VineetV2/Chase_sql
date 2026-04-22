"""Database utilities for CHASE-SQL. sqlite3 only — no pandas."""

import json
import sqlite3
import threading
from pathlib import Path

from src.logger import get_logger

logger = get_logger(__name__)


def execute_sql(db_path: str, sql: str, timeout: int = 10) -> tuple:
    """Execute SQL on a SQLite database with timeout.

    Returns:
        (rows, None) on success — rows is a list of tuples (may be empty).
        (None, error_string) on error or timeout.
    """
    result = {"rows": None, "error": None}

    def _run():
        try:
            # timeout=5 causes sqlite3 to stop waiting on locks quickly
            conn = sqlite3.connect(db_path, timeout=5)
            conn.execute("PRAGMA journal_mode=WAL")
            cursor = conn.cursor()
            cursor.execute(sql)
            result["rows"] = cursor.fetchall()
            conn.close()
        except Exception as e:
            result["error"] = str(e)

    thread = threading.Thread(target=_run)
    thread.start()
    thread.join(timeout=timeout)

    if thread.is_alive():
        return None, f"Query timed out after {timeout}s"

    if result["error"] is not None:
        return None, result["error"]

    return result["rows"], None


def get_schema(db_path: str) -> dict:
    """Return {table_name: [col1, col2, ...]} for all tables."""
    conn = sqlite3.connect(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = [row[0] for row in cursor.fetchall()]

        schema = {}
        for table in tables:
            cursor.execute(f'PRAGMA table_info("{table}")')
            schema[table] = [row[1] for row in cursor.fetchall()]

        return schema
    finally:
        conn.close()


def get_sample_values(db_path: str, table: str, col: str, n: int = 3) -> list:
    """Return up to n distinct non-null values from a column."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    try:
        cursor.execute(
            f'SELECT DISTINCT "{col}" FROM "{table}" WHERE "{col}" IS NOT NULL LIMIT {n}'
        )
        values = [row[0] for row in cursor.fetchall()]
    except Exception:
        values = []
    conn.close()
    return values


def serialize_schema(db_path: str, tables_json_path: str) -> str:
    """Build comprehensive schema string with types, descriptions, PKs, FKs, samples.

    tables_json_path points to BIRD's tables.json file.
    """
    schema_info = _load_tables_json(db_path, tables_json_path)
    if schema_info is None:
        return _serialize_schema_basic(db_path)

    return _build_schema_string(db_path, schema_info)


def build_linked_schema_string(
    linked: dict, db_path: str, tables_json_path: str
) -> str:
    """Build schema string for only the linked (relevant) tables/columns."""
    schema_info = _load_tables_json(db_path, tables_json_path)
    if schema_info is None:
        return _serialize_schema_basic(db_path)

    return _build_schema_string(
        db_path,
        schema_info,
        filter_tables=linked.get("relevant_tables"),
        filter_columns=linked.get("relevant_columns"),
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _load_tables_json(db_path: str, tables_json_path: str) -> dict | None:
    """Load and find the matching entry in BIRD's tables.json."""
    db_id = Path(db_path).stem
    try:
        with open(tables_json_path) as f:
            all_tables = json.load(f)
        for entry in all_tables:
            if entry["db_id"] == db_id:
                return entry
    except Exception as e:
        logger.warning(f"Could not load tables.json: {e}")
    return None


def _serialize_schema_basic(db_path: str) -> str:
    """Fallback: schema from PRAGMA only (no descriptions/FKs)."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = [row[0] for row in cursor.fetchall()]

    lines = []
    for table in tables:
        lines.append(f"Table: {table}")
        cursor.execute(f'PRAGMA table_info("{table}")')
        for row in cursor.fetchall():
            col_name, col_type = row[1], row[2]
            pk_marker = " (PK)" if row[5] else ""
            samples = get_sample_values(db_path, table, col_name)
            sample_str = f" | Examples: {samples}" if samples else ""
            lines.append(f"  - {col_name} ({col_type}){pk_marker}{sample_str}")
        lines.append("")

    conn.close()
    return "\n".join(lines)


def _build_schema_string(
    db_path: str,
    schema_info: dict,
    filter_tables: list = None,
    filter_columns: dict = None,
) -> str:
    """Build schema string from BIRD tables.json metadata."""
    table_names = schema_info["table_names_original"]
    col_entries = schema_info["column_names_original"]
    col_types = schema_info.get("column_types", [])
    raw_pks = schema_info.get("primary_keys", [])
    pk_indices = set()
    for pk in raw_pks:
        if isinstance(pk, list):
            pk_indices.update(pk)
        else:
            pk_indices.add(pk)
    fk_pairs = schema_info.get("foreign_keys", [])

    # Column descriptions if available
    col_descriptions = schema_info.get("column_names", col_entries)

    lines = []

    for t_idx, table in enumerate(table_names):
        if filter_tables and table not in filter_tables:
            continue

        lines.append(f"Table: {table}")

        # Columns for this table
        for c_idx, (tbl_idx, col_name) in enumerate(col_entries):
            if tbl_idx != t_idx:
                continue
            if col_name == "*":
                continue
            if filter_columns and table in filter_columns:
                if col_name not in filter_columns[table]:
                    continue

            col_type = col_types[c_idx] if c_idx < len(col_types) else "TEXT"
            pk_marker = " (PK)" if c_idx in pk_indices else ""

            # Description from tables.json
            desc = ""
            if c_idx < len(col_descriptions):
                desc_entry = col_descriptions[c_idx]
                if isinstance(desc_entry, list) and len(desc_entry) > 1:
                    desc_text = desc_entry[1]
                    if desc_text != col_name:
                        desc = f" -- {desc_text}"

            samples = get_sample_values(db_path, table, col_name)
            sample_str = f" | Examples: {samples}" if samples else ""

            lines.append(
                f"  - {col_name} ({col_type}){pk_marker}{desc}{sample_str}"
            )

        lines.append("")

    # Foreign keys
    fk_lines = []
    for col_a_idx, col_b_idx in fk_pairs:
        if col_a_idx >= len(col_entries) or col_b_idx >= len(col_entries):
            continue
        tbl_a_idx, col_a = col_entries[col_a_idx]
        tbl_b_idx, col_b = col_entries[col_b_idx]
        if tbl_a_idx < 0 or tbl_b_idx < 0:
            continue
        tbl_a = table_names[tbl_a_idx]
        tbl_b = table_names[tbl_b_idx]

        if filter_tables:
            if tbl_a not in filter_tables and tbl_b not in filter_tables:
                continue

        fk_lines.append(f"FK: {tbl_a}.{col_a} -> {tbl_b}.{col_b}")

    if fk_lines:
        lines.append("Foreign Keys:")
        lines.extend(f"  {fk}" for fk in fk_lines)

    return "\n".join(lines)
