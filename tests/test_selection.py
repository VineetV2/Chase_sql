"""Tests for src/selection.py."""

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.selection import (
    tournament_select,
    _extract_tables_from_sql,
    _filter_schema_for_tables,
    _preview_result_rows,
    _trim_schema_for_prompt,
)


@pytest.fixture
def mock_selector():
    selector = MagicMock()
    selector.mode = "zeroshot_gemini"
    selector.compare = MagicMock(return_value="A")
    return selector


class TestExtractTablesFromSql:
    def test_simple_select(self):
        tables = _extract_tables_from_sql("SELECT name FROM departments")
        assert "departments" in tables

    def test_join(self):
        sql = "SELECT e.name FROM employees e JOIN departments d ON e.dept_id = d.dept_id"
        tables = _extract_tables_from_sql(sql)
        assert "employees" in tables
        assert "departments" in tables

    def test_subquery(self):
        sql = "SELECT name FROM employees WHERE dept_id IN (SELECT dept_id FROM departments)"
        tables = _extract_tables_from_sql(sql)
        assert "employees" in tables
        assert "departments" in tables

    def test_quoted_table(self):
        sql = 'SELECT name FROM "departments"'
        tables = _extract_tables_from_sql(sql)
        assert "departments" in tables


class TestFilterSchemaForTables:
    def test_filters_to_specified_tables(self, linked_schema):
        filtered = _filter_schema_for_tables(linked_schema, {"departments"})
        assert "departments" in filtered
        assert "employees" not in filtered.split("Foreign Keys:")[0]

    def test_keeps_all_when_all_specified(self, linked_schema):
        filtered = _filter_schema_for_tables(
            linked_schema, {"departments", "employees"}
        )
        assert "departments" in filtered
        assert "employees" in filtered

    def test_keeps_relevant_fks(self, linked_schema):
        filtered = _filter_schema_for_tables(
            linked_schema, {"employees"}
        )
        # FK involves employees, so it should be kept
        assert "FK:" in filtered

    def test_empty_tables_returns_full(self, linked_schema):
        filtered = _filter_schema_for_tables(linked_schema, set())
        assert filtered == linked_schema

    def test_trim_schema_for_prompt_caps_long_schema(self):
        long_schema = "Table: foo\n" + ("col\n" * 5000)
        trimmed = _trim_schema_for_prompt(long_schema, max_chars=200)
        assert len(trimmed) <= 200 + len("\n...[schema truncated]...\n")
        assert "[schema truncated]" in trimmed

    def test_preview_result_rows_is_capped(self):
        preview = _preview_result_rows(frozenset((("x" * 300,),)), max_chars=50)
        assert len(preview) <= 50


class TestTournamentSelect:
    def test_empty_candidates(self, mock_selector, sample_db, linked_schema):
        sql, idx = tournament_select(
            [], "question", "", linked_schema, sample_db, mock_selector
        )
        assert sql == ""
        assert idx == -1

    def test_single_candidate(self, mock_selector, sample_db, linked_schema):
        sql, idx = tournament_select(
            ["SELECT 1"], "question", "", linked_schema, sample_db, mock_selector
        )
        assert sql == "SELECT 1"
        assert idx == 0

    def test_identical_results_skip_comparison(self, mock_selector, sample_db, linked_schema):
        # Both queries return the same result
        candidates = [
            "SELECT name FROM departments ORDER BY name",
            "SELECT name FROM departments ORDER BY name",
        ]
        sql, idx = tournament_select(
            candidates, "question", "", linked_schema, sample_db, mock_selector
        )
        # No LLM calls should be made for identical results
        mock_selector.compare.assert_not_called()

    def test_different_results_calls_both_orderings(self, mock_selector, sample_db, linked_schema):
        candidates = [
            "SELECT name FROM departments WHERE dept_id = 1",
            "SELECT name FROM departments WHERE dept_id = 2",
        ]
        sql, idx = tournament_select(
            candidates, "question", "", linked_schema, sample_db, mock_selector
        )
        # Should call compare exactly 2 times (both orderings)
        assert mock_selector.compare.call_count == 2

    def test_winner_has_highest_score(self, mock_selector, sample_db, linked_schema):
        # AB="A" (i wins), BA="B" (i wins) -> candidate 0 gets 2 pts per pair
        mock_selector.compare.side_effect = ["A", "B", "A", "B", "A", "B"]
        candidates = [
            "SELECT name FROM departments WHERE dept_id = 1",
            "SELECT name FROM departments WHERE dept_id = 2",
            "SELECT COUNT(*) FROM departments",
        ]
        sql, idx = tournament_select(
            candidates, "question", "", linked_schema, sample_db, mock_selector
        )
        assert idx == 0

    def test_tiebreak_arbitrary(self, mock_selector, sample_db, linked_schema):
        """Paper: tie-break by selecting one arbitrarily (first encountered)."""
        mock_selector.compare.side_effect = ["A", "A"]
        candidates = [
            "SELECT name FROM departments WHERE dept_id = 1",
            "SELECT 1",
        ]
        sql, idx = tournament_select(
            candidates, "question", "", linked_schema, sample_db, mock_selector
        )
        assert idx == 0  # first tied candidate wins

    def test_identical_results_only_first_gets_point(self, mock_selector, sample_db, linked_schema):
        """Algorithm 3: when er(ci,D)==er(cj,D), only ci (first index) gets +1."""
        candidates = [
            "SELECT name FROM departments ORDER BY name",
            "SELECT name FROM departments ORDER BY name",
        ]
        sql, idx = tournament_select(
            candidates, "question", "", linked_schema, sample_db, mock_selector
        )
        assert idx == 0
        mock_selector.compare.assert_not_called()
