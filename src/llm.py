"""LLM wrapper with caching, retry, and multi-provider support for CHASE-SQL."""

import hashlib
import json
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv

from src.logger import get_logger

load_dotenv()
logger = get_logger(__name__)


def _normalize_text_content(content) -> str:
    """Normalize SDK response content to a plain string.

    Some OpenAI-compatible backends return message.content as a list of
    content-part dicts instead of a raw string. Convert those shapes into
    text before downstream regex processing.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if text is not None:
                    parts.append(str(text))
            else:
                text = getattr(item, "text", None)
                if text is not None:
                    parts.append(str(text))
                else:
                    parts.append(str(item))
        return "\n".join(part for part in parts if part)
    if isinstance(content, dict):
        text = content.get("text")
        return str(text) if text is not None else json.dumps(content)

    text = getattr(content, "text", None)
    if text is not None:
        return str(text)
    return str(content)


def strip_markdown(text: str) -> str:
    """Remove markdown code fences from LLM output."""
    text = _normalize_text_content(text)
    # Remove ```sql ... ``` or ``` ... ```
    text = re.sub(r"```(?:sql)?\s*\n?", "", text)
    text = re.sub(r"\n?```", "", text)
    return text.strip()


class LLM:
    """Unified LLM interface with caching and retry logic.

    Supported models: gemini-1.5-pro, claude-3.5-sonnet, mistral-large, gpt-4o,
                      openai/gpt-oss-120b, openai/gpt-oss-20b (via OpenRouter),
                      local:<model_name_or_path> (via vLLM local server)
    """

    def __init__(self, model: str, config: dict):
        self.model = model
        self.config = config
        self.cache_dir = Path(config.get("cache_dir", "cache/"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.default_temperature = config.get("temperature", 0.8)

        # Lazy-init clients
        self._client = None

    def generate(self, prompt: str, temperature: float = None) -> str:
        """Generate a response. Uses config temperature if not specified."""
        temp = temperature if temperature is not None else self.default_temperature

        # Check cache — include temperature so different temps don't share entries
        cache_key = hashlib.md5((self.model + str(temp) + prompt).encode()).hexdigest()
        cached = self._cache_get(cache_key)
        if cached is not None:
            logger.debug("Cache hit", extra={"data": {"model": self.model, "cache_key": cache_key}})
            return cached

        # API call with retry
        start = time.time()
        response = self._call_api(prompt, temp)
        latency_ms = int((time.time() - start) * 1000)

        logger.info(
            "LLM call",
            extra={"data": {
                "model": self.model,
                "prompt_len": len(prompt),
                "response_len": len(response),
                "cache_hit": False,
                "latency_ms": latency_ms,
            }},
        )

        # Save to cache
        self._cache_set(cache_key, prompt, response)
        return response

    def _call_api(self, prompt: str, temperature: float) -> str:
        """Call the appropriate API with retry logic."""
        max_retries = 3
        backoff = [1, 2, 4]

        for attempt in range(max_retries + 1):
            try:
                if self.model.startswith("gemini"):
                    return self._call_gemini(prompt, temperature)
                elif self.model.startswith("claude"):
                    return self._call_claude(prompt, temperature)
                elif self.model.startswith("mistral"):
                    return self._call_mistral(prompt, temperature)
                elif self.model.startswith("gpt"):
                    return self._call_openai(prompt, temperature)
                elif self.model.startswith("openai/"):
                    return self._call_openrouter(prompt, temperature)
                elif self.model.startswith("local:"):
                    if self.config.get("local_backend", "vllm") == "transformers":
                        return self._call_local_transformers(prompt, temperature)
                    return self._call_local_vllm(prompt, temperature)
                else:
                    raise ValueError(f"Unsupported model: {self.model}")
            except Exception as e:
                err_str = str(e).lower()
                is_retryable = (
                    "rate" in err_str
                    or "overloaded" in err_str
                    or re.search(r"\b(?:429|500|502|503|504)\b", err_str) is not None
                )
                if is_retryable and attempt < max_retries:
                    wait = backoff[attempt]
                    logger.warning(
                        f"Retryable error (attempt {attempt + 1}/{max_retries}): {e}. "
                        f"Waiting {wait}s..."
                    )
                    time.sleep(wait)
                else:
                    raise

    def _call_gemini(self, prompt: str, temperature: float) -> str:
        import google.generativeai as genai

        genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
        model = genai.GenerativeModel(self.model)
        response = model.generate_content(
            prompt,
            generation_config={"temperature": temperature},
        )
        return strip_markdown(response.text)

    def _call_claude(self, prompt: str, temperature: float) -> str:
        import anthropic

        client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        response = client.messages.create(
            model=self.model,
            max_tokens=4096,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
        )
        return strip_markdown(response.content[0].text)

    def _call_mistral(self, prompt: str, temperature: float) -> str:
        from mistralai import Mistral

        client = Mistral(api_key=os.getenv("MISTRAL_API_KEY"))
        response = client.chat.complete(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
        )
        return strip_markdown(response.choices[0].message.content)

    def _call_openai(self, prompt: str, temperature: float) -> str:
        from openai import OpenAI

        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
        )
        return strip_markdown(_normalize_text_content(response.choices[0].message.content))

    def _call_openrouter(self, prompt: str, temperature: float) -> str:
        from openai import OpenAI

        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.getenv("OPENROUTER_API_KEY"),
        )
        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
        )
        return strip_markdown(_normalize_text_content(response.choices[0].message.content))

    def _call_local_vllm(self, prompt: str, temperature: float) -> str:
        """Call a locally served model via vLLM's OpenAI-compatible API."""
        from openai import OpenAI

        base_url = os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")
        client = OpenAI(base_url=base_url, api_key="not-needed")
        model_name = self.model.removeprefix("local:")
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=4096,
        )
        return strip_markdown(_normalize_text_content(response.choices[0].message.content))

    def _call_local_transformers(self, prompt: str, temperature: float) -> str:
        """Load model directly via HuggingFace transformers + accelerate (no vLLM)."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_name = self.model.removeprefix("local:")

        if not hasattr(self, "_hf_model"):
            logger.info(f"Loading {model_name} with device_map=auto (bf16) ...")
            self._hf_tokenizer = AutoTokenizer.from_pretrained(
                model_name, trust_remote_code=True
            )
            self._hf_model = AutoModelForCausalLM.from_pretrained(
                model_name,
                device_map="auto",
                dtype=torch.bfloat16,
                trust_remote_code=True,
            )
            self._hf_model.train(False)
            logger.info("Model loaded and ready.")

        if hasattr(self._hf_tokenizer, "apply_chat_template"):
            text = self._hf_tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            text = prompt

        inputs = self._hf_tokenizer(text, return_tensors="pt")
        first_device = next(self._hf_model.parameters()).device
        inputs = {k: v.to(first_device) for k, v in inputs.items()}

        with torch.no_grad():
            out = self._hf_model.generate(
                **inputs,
                max_new_tokens=1024,
                temperature=temperature if temperature > 0 else 1.0,
                do_sample=temperature > 0,
                pad_token_id=self._hf_tokenizer.eos_token_id,
            )

        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        return strip_markdown(
            self._hf_tokenizer.decode(new_tokens, skip_special_tokens=True)
        )

    # ---- Cache helpers ----

    def _cache_get(self, cache_key: str) -> str | None:
        cache_path = self.cache_dir / f"{cache_key}.json"
        if cache_path.exists():
            try:
                with open(cache_path) as f:
                    data = json.load(f)
                return data["response"]
            except Exception:
                return None
        return None

    def _cache_set(self, cache_key: str, prompt: str, response: str):
        cache_path = self.cache_dir / f"{cache_key}.json"
        try:
            with open(cache_path, "w") as f:
                json.dump(
                    {"model": self.model, "prompt": prompt, "response": response},
                    f,
                )
        except Exception as e:
            logger.warning(f"Failed to write cache: {e}")
