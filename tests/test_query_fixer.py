"""Tests for src/query_fixer.py."""

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.query_fixer import fix_candidate, fix_all_candidates


class TestFixCandidate:
    def test_valid_sql_returns_immediately(self, sample_db, mock_llm, linked_schema):
        sql = "SELECT name FROM departments"
        fixed = fix_candidate(
            sql, "List departments", "", linked_schema,
            sample_db, mock_llm, beta=3
        )
        assert fixed == sql
        mock_llm.generate.assert_not_called()

    def test_fixes_syntax_error(self, sample_db, mock_llm, linked_schema):
        mock_llm.generate.return_value = "SELECT name FROM departments"
        fixed = fix_candidate(
            "SELEC name FROM departments", "List departments", "",
            linked_schema, sample_db, mock_llm, beta=3
        )
        assert fixed == "SELECT name FROM departments"

    def test_fixes_empty_result(self, sample_db, mock_llm, linked_schema):
        mock_llm.generate.return_value = "SELECT name FROM departments"
        fixed = fix_candidate(
            "SELECT name FROM departments WHERE dept_id = 999",
            "List departments", "", linked_schema,
            sample_db, mock_llm, beta=3
        )
        assert fixed == "SELECT name FROM departments"

    def test_respects_beta_limit(self, sample_db, mock_llm, linked_schema):
        mock_llm.generate.return_value = "STILL BROKEN SQL"
        result = fix_candidate(
            "INVALID SQL", "question", "", linked_schema,
            sample_db, mock_llm, beta=2
        )
        assert result is None
        assert mock_llm.generate.call_count == 2

    def test_returns_none_on_total_failure(self, sample_db, mock_llm, linked_schema):
        """Algorithm 4: candidates that fail all beta attempts are dropped."""
        mock_llm.generate.return_value = "STILL BROKEN SQL"
        result = fix_candidate(
            "INVALID SQL", "question", "", linked_schema,
            sample_db, mock_llm, beta=2
        )
        assert result is None

    def test_stops_on_successful_fix(self, sample_db, mock_llm, linked_schema):
        mock_llm.generate.return_value = "SELECT name FROM departments"
        fixed = fix_candidate(
            "SELEC name FROM departments", "question", "",
            linked_schema, sample_db, mock_llm, beta=3
        )
        assert fixed == "SELECT name FROM departments"
        assert mock_llm.generate.call_count == 1


class TestFixAllCandidates:
    def test_fixes_all_candidates(self, sample_db, mock_llm, linked_schema):
        candidates = [
            "SELECT name FROM departments",
            "SELECT name FROM employees",
        ]
        fixed = fix_all_candidates(
            candidates, "question", "", linked_schema,
            sample_db, mock_llm, beta=3
        )
        assert len(fixed) == 2
        assert fixed[0] == candidates[0]
        assert fixed[1] == candidates[1]

    def test_drops_unfixable_candidates(self, sample_db, mock_llm, linked_schema):
        """Algorithm 4: unfixable candidates are excluded from output."""
        mock_llm.generate.return_value = "STILL BROKEN"
        candidates = ["INVALID1", "INVALID2", "SELECT name FROM departments"]
        fixed = fix_all_candidates(
            candidates, "question", "", linked_schema,
            sample_db, mock_llm, beta=1
        )
        assert len(fixed) == 1
        assert fixed[0] == "SELECT name FROM departments"
