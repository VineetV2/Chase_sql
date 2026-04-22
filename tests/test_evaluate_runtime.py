"""Tests for evaluation runtime safeguards and local LLM routing."""

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.evaluate import validate_runtime_config
from src.llm import LLM


class TestValidateRuntimeConfig:
    def test_rejects_phase_all_for_local_generation_with_finetuned_qwen_selector(self):
        config = {
            "generation_model": "local:openai/gpt-oss-120b",
            "selector_mode": "finetuned_qwen",
            "local_backend": "vllm",
        }

        with pytest.raises(ValueError, match="phase generate.*phase select"):
            validate_runtime_config(config, phase="all", selector_mode="finetuned_qwen")

    def test_allows_generate_phase_for_local_generation_with_finetuned_qwen_selector(self):
        config = {
            "generation_model": "local:openai/gpt-oss-120b",
            "selector_mode": "finetuned_qwen",
            "local_backend": "vllm",
        }

        validate_runtime_config(config, phase="generate", selector_mode="finetuned_qwen")


class TestLocalLlmRouting:
    def test_local_model_uses_vllm_when_backend_not_specified(self, sample_config):
        sample_config["generation_model"] = "local:openai/gpt-oss-120b"
        sample_config.pop("local_backend", None)
        llm = LLM(sample_config["generation_model"], sample_config)

        with patch.object(llm, "_call_local_vllm", return_value="SELECT 1") as mock_vllm:
            with patch.object(llm, "_call_local_transformers", return_value="SELECT 2") as mock_tf:
                result = llm._call_api("prompt", 0.0)

        assert result == "SELECT 1"
        mock_vllm.assert_called_once_with("prompt", 0.0)
        mock_tf.assert_not_called()

    def test_local_model_uses_transformers_when_explicitly_requested(self, sample_config):
        sample_config["generation_model"] = "local:openai/gpt-oss-120b"
        sample_config["local_backend"] = "transformers"
        llm = LLM(sample_config["generation_model"], sample_config)

        with patch.object(llm, "_call_local_vllm", return_value="SELECT 1") as mock_vllm:
            with patch.object(llm, "_call_local_transformers", return_value="SELECT 2") as mock_tf:
                result = llm._call_api("prompt", 0.0)

        assert result == "SELECT 2"
        mock_tf.assert_called_once_with("prompt", 0.0)
        mock_vllm.assert_not_called()
