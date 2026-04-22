"""Tests for src/candidate_gen.py."""

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.candidate_gen import (
    CandidateGenerator,
    extract_final_sql,
    extract_sql_from_response,
    _shuffle_schema,
)


class TestExtractFinalSql:
    def test_with_final_sql_marker(self):
        response = "Step 1...\nStep 2...\nFinal SQL: SELECT name FROM employees"
        assert extract_final_sql(response) == "SELECT name FROM employees"

    def test_with_lowercase_marker(self):
        response = "analysis...\nfinal sql: SELECT COUNT(*) FROM departments"
        assert extract_final_sql(response) == "SELECT COUNT(*) FROM departments"

    def test_fallback_to_last_select(self):
        response = "Here is a query:\nSELECT 1\n\nSELECT name FROM employees WHERE salary > 90000"
        result = extract_final_sql(response)
        assert "SELECT" in result

    def test_empty_response(self):
        assert extract_final_sql("no sql here") == ""


class TestExtractSqlFromResponse:
    def test_delegates_to_final_sql(self):
        response = "Final SQL: SELECT 1"
        assert extract_sql_from_response(response) == "SELECT 1"

    def test_fallback_returns_stripped(self):
        response = "  SELECT name FROM employees  "
        result = extract_sql_from_response(response)
        assert result == "SELECT name FROM employees"


class TestShuffleSchema:
    def test_preserves_all_tables(self, linked_schema):
        shuffled = _shuffle_schema(linked_schema)
        assert "departments" in shuffled
        assert "employees" in shuffled

    def test_preserves_all_columns(self, linked_schema):
        shuffled = _shuffle_schema(linked_schema)
        assert "dept_id" in shuffled
        assert "salary" in shuffled
        assert "emp_id" in shuffled

    def test_output_differs_sometimes(self, linked_schema):
        """Schema shuffle should produce different orderings (probabilistic)."""
        results = set()
        for _ in range(20):
            results.add(_shuffle_schema(linked_schema))
        # With 2 tables and multiple columns, should get at least 2 distinct orderings
        assert len(results) >= 2


class TestCandidateGenerator:
    def test_generate_all_deduplicates(self, sample_config, mock_llm, linked_schema):
        # All strategies return the same SQL
        mock_llm.generate.return_value = "Final SQL: SELECT COUNT(*) FROM departments"
        sample_config["num_candidates_per_strategy"] = 2

        gen = CandidateGenerator(sample_config, mock_llm)
        candidates = gen.generate_all(
            "How many departments?", "", linked_schema, "{}"
        )

        # Should deduplicate identical SQL
        assert len(candidates) == 1

    def test_generate_dc_returns_list(self, sample_config, mock_llm, linked_schema):
        mock_llm.generate.return_value = "Final SQL: SELECT name FROM departments"
        sample_config["num_candidates_per_strategy"] = 2

        gen = CandidateGenerator(sample_config, mock_llm)
        candidates = gen.generate_dc(
            "List departments", "", linked_schema, "{}"
        )
        assert isinstance(candidates, list)
        assert len(candidates) <= 2

    def test_generate_qp_returns_list(self, sample_config, mock_llm, linked_schema):
        mock_llm.generate.return_value = "SELECT AVG(salary) FROM employees"
        sample_config["num_candidates_per_strategy"] = 2

        gen = CandidateGenerator(sample_config, mock_llm)
        candidates = gen.generate_qp(
            "Average salary", "", linked_schema, "{}"
        )
        assert isinstance(candidates, list)

    def test_generate_os_handles_parse_failure(self, sample_config, mock_llm, linked_schema):
        # Rf/Rt generation fails, but final generation still works
        mock_llm.generate.side_effect = [
            "not json",  # Rf
            "not json",  # Rt
            "SELECT 1",  # candidate 1
            "SELECT 2",  # candidate 2
        ]
        sample_config["num_candidates_per_strategy"] = 2

        gen = CandidateGenerator(sample_config, mock_llm)
        candidates = gen.generate_os(
            "question", "", linked_schema, "{}"
        )
        assert isinstance(candidates, list)

    def test_deduplicate_case_insensitive(self, sample_config, mock_llm):
        gen = CandidateGenerator(sample_config, mock_llm)
        candidates = [
            "SELECT name FROM departments",
            "select name from departments",
            "SELECT name FROM employees",
        ]
        result = gen._deduplicate(candidates)
        assert len(result) == 2
