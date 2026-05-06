"""Tests for src/value_retrieval.py.

Note: datasketch MinHashLSH requires pickle serialization — this is by design
and used only for controlled test fixtures, not untrusted content.
"""

import json
import os
import pickle
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.value_retrieval import ValueRetriever


@pytest.fixture
def mock_lsh_index(tmp_path):
    """Create a mock LSH index file (datasketch requires pickle)."""
    from datasketch import MinHash, MinHashLSH

    lsh = MinHashLSH(threshold=0.3, num_perm=128)

    entries = [
        "departments.name:::Engineering",
        "departments.name:::Sales",
        "departments.location:::NYC",
        "employees.name:::Alice",
        "employees.name:::Bob",
    ]
    for entry in entries:
        m = MinHash(num_perm=128)
        for token in entry.split(":::")[-1].lower().split():
            m.update(token.encode("utf8"))
        lsh.insert(entry, m)

    path = tmp_path / "test.pkl"
    with open(path, "wb") as f:
        pickle.dump(lsh, f)
    return str(tmp_path)


@pytest.fixture
def retriever_config(mock_lsh_index):
    return {
        "preprocessed_dir": mock_lsh_index,
        "lsh_top_k": 3,
        "lsh_num_perm": 128,
        "lsh_rerank_embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    }


class TestValueRetriever:
    def test_retrieve_returns_dict(self, retriever_config, mock_llm):
        mock_llm.generate.return_value = '["Engineering"]'
        retriever = ValueRetriever(retriever_config, mock_llm)
        retriever._embed_model = _DummyEmbed()

        result = retriever.retrieve(
            "How many employees in Engineering?",
            "Engineering department",
            "test",
            "departments(dept_id, name, location)"
        )
        assert isinstance(result, dict)

    def test_retrieve_empty_when_no_lsh_index(self, sample_config, mock_llm):
        sample_config["preprocessed_dir"] = "/nonexistent"
        retriever = ValueRetriever(sample_config, mock_llm)

        result = retriever.retrieve("question", "evidence", "no_db", "schema")
        assert result == {}

    def test_retrieve_empty_on_keyword_parse_failure(self, retriever_config, mock_llm):
        mock_llm.generate.return_value = "not valid json"
        retriever = ValueRetriever(retriever_config, mock_llm)

        result = retriever.retrieve("question", "", "test", "schema")
        assert result == {}

    def test_extract_keywords_returns_list(self, retriever_config, mock_llm):
        mock_llm.generate.return_value = '["NYC", "Engineering"]'
        retriever = ValueRetriever(retriever_config, mock_llm)

        keywords = retriever._extract_keywords("question", "evidence", "schema")
        assert keywords == ["NYC", "Engineering"]

    def test_rerank_returns_top_k(self, retriever_config, mock_llm):
        retriever = ValueRetriever(retriever_config, mock_llm)
        retriever._embed_model = _DummyEmbed()
        candidates = ["Engineering", "Sales", "HR", "Marketing", "Finance"]
        result = retriever._rerank("Engineering", candidates, top_k=2)
        assert len(result) <= 2
        assert "Engineering" in result

    def test_rerank_empty_candidates(self, retriever_config, mock_llm):
        retriever = ValueRetriever(retriever_config, mock_llm)
        result = retriever._rerank("test", [], top_k=3)
        assert result == []

    def test_rerank_normalizes_non_string_candidates(self, retriever_config, mock_llm):
        retriever = ValueRetriever(retriever_config, mock_llm)
        retriever._embed_model = _DummyEmbed()
        result = retriever._rerank("123", [123, 4567], top_k=2)
        assert set(result) == {"123", "4567"}


class _DummyEmbed:
    def encode(self, text, normalize_embeddings=True):
        text = str(text)
        return np.array([float(len(text))], dtype=float)
