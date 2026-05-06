"""Tests for src/llm.py."""

import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.llm import LLM, _normalize_text_content, strip_markdown


def test_normalize_text_content_from_content_parts():
    content = [
        {"type": "text", "text": "SELECT 1"},
        {"type": "text", "text": "FROM dual"},
    ]
    assert _normalize_text_content(content) == "SELECT 1\nFROM dual"


def test_strip_markdown_accepts_content_parts():
    content = [{"type": "text", "text": "```sql\nSELECT 1\n```"}]
    assert strip_markdown(content) == "SELECT 1"


def test_call_api_does_not_retry_bad_request_context_overflow(tmp_path):
    llm = LLM("local:openai/gpt-oss-120b", {"cache_dir": str(tmp_path)})
    calls = {"count": 0}

    def fail_once(prompt, temperature):
        calls["count"] += 1
        raise Exception(
            "Error code: 400 - {'error': {'message': "
            "\"Input length (33503) exceeds model's maximum context length (32768).\"}}"
        )

    llm._call_local_vllm = fail_once

    with patch("src.llm.time.sleep") as sleep_mock:
        try:
            llm.generate("prompt", temperature=0.0)
        except Exception:
            pass

    assert calls["count"] == 1
    sleep_mock.assert_not_called()
