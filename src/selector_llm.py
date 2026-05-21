"""Selector LLM — binary comparison model for CHASE-SQL.

Returns "A" or "B" for pairwise SQL comparison.
All modes use IDENTICAL selection prompt.
"""

import re
import threading

from src.logger import get_logger
from src.llm import LLM

logger = get_logger(__name__)

DEFAULT_QWEN_MAX_INPUT_TOKENS = 24000
DEFAULT_QWEN_MAX_NEW_TOKENS = 8


class SelectorLLM:
    """Binary selector: compares two SQL candidates and returns 'A' or 'B'.

    Modes:
        zeroshot_gemini: Gemini 1.5 Pro (no fine-tuning)
        zeroshot_claude: Claude-3.5-Sonnet (no fine-tuning)
        zeroshot_local: local vLLM endpoint (gpt-oss-120b)
        finetuned_qwen: Qwen2.5-Coder + LoRA (4-bit, device_map="auto")
    """

    def __init__(self, mode: str, config: dict):
        self.mode = mode
        self.config = config
        self._model = None
        # Mutex for local GPU model — PyTorch inference is not thread-safe
        self._lock = threading.Lock()

        if mode == "zeroshot_gemini":
            self._model = LLM("gemini-1.5-pro", config)
        elif mode == "zeroshot_claude":
            self._model = LLM("claude-3.5-sonnet", config)
        elif mode == "zeroshot_local":
            # Ensure local: prefix so LLM routes to _call_local_vllm, not OpenRouter
            gen_model = config.get("generation_model", "local:openai/gpt-oss-120b")
            if not gen_model.startswith("local:"):
                gen_model = f"local:{gen_model}"
            self._model = LLM(gen_model, config)
        elif mode == "finetuned_qwen":
            self._init_qwen()
        else:
            raise ValueError(
                f"Unsupported selector mode: {mode!r}. "
                "Choose from: zeroshot_gemini, zeroshot_claude, zeroshot_local, finetuned_qwen"
            )

    def _init_qwen(self):
        """Load fine-tuned Qwen2.5-Coder with LoRA in 4-bit (QLoRA inference)."""
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import PeftModel
        import torch

        model_path = self.config.get("qwen_selector_model_path", "models/selector_lora_qwen")
        base_model = "Qwen/Qwen2.5-Coder-7B-Instruct"

        logger.info(f"Loading Qwen selector from {model_path}")

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

        self._tokenizer = AutoTokenizer.from_pretrained(base_model)
        base = AutoModelForCausalLM.from_pretrained(
            base_model,
            quantization_config=bnb_config,
            device_map="auto",
        )
        self._qwen_model = PeftModel.from_pretrained(base, model_path)
        self._qwen_model.eval()

    def compare(self, prompt: str) -> str:
        """Compare two SQL candidates. Returns 'A' or 'B'."""
        if self.mode.startswith("zeroshot"):
            raw = self._model.generate(prompt, temperature=0.0)
        elif self.mode == "finetuned_qwen":
            with self._lock:
                raw = self._infer_qwen(prompt)
        else:
            raw = "A"

        return self._parse_ab(raw)

    def _infer_qwen(self, prompt: str) -> str:
        """Run inference on fine-tuned Qwen (must be called under self._lock)."""
        import torch

        messages = [{"role": "user", "content": prompt}]
        text = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        # Use first parameter's device — safe with multi-GPU device_map="auto"
        first_device = next(self._qwen_model.parameters()).device
        max_input_tokens = self.config.get(
            "qwen_selector_max_input_tokens",
            DEFAULT_QWEN_MAX_INPUT_TOKENS,
        )
        inputs = self._tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_input_tokens,
        ).to(first_device)

        with torch.no_grad():
            outputs = self._qwen_model.generate(
                **inputs,
                max_new_tokens=self.config.get(
                    "qwen_selector_max_new_tokens",
                    DEFAULT_QWEN_MAX_NEW_TOKENS,
                ),
                do_sample=False,
                pad_token_id=self._tokenizer.eos_token_id,
                eos_token_id=self._tokenizer.eos_token_id,
            )

        response = self._tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )
        return response.strip()

    def _parse_ab(self, raw: str) -> str:
        """Extract 'A' or 'B' from response. Default to 'A' if unclear."""
        raw = raw.strip()
        if raw:
            first = raw[0].upper()
            if first in ("A", "B"):
                return first
        # Search for A or B anywhere
        match = re.search(r'\b([ABab])\b', raw)
        if match:
            return match.group(1).upper()
        logger.warning(f"Could not parse A/B from selector output: {raw!r}, defaulting to A")
        return "A"
