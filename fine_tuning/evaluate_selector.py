#!/usr/bin/env python3
"""Evaluate selector binary accuracy across all modes."""

import argparse
import json
import os
import sys
from pathlib import Path

import yaml
import jsonlines

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.logger import get_logger
from src.selector_llm import SelectorLLM

logger = get_logger(__name__)

SELECTION_PROMPT = """Given a question and two SQL queries, which one is more likely correct?
Answer with only the letter A or B. No explanation.

Question: {question}
Evidence: {evidence}
Schema: {schema}

SQL A: {sql_a}
Result A (first 5 rows): {result_a}

SQL B: {sql_b}
Result B (first 5 rows): {result_b}"""


def evaluate_mode(mode: str, config: dict, val_pairs: list) -> float:
    """Evaluate a single selector mode on validation pairs."""
    selector = SelectorLLM(mode, config)

    correct = 0
    total = 0

    for pair in val_pairs:
        prompt = SELECTION_PROMPT.format(
            question=pair["question"],
            evidence=pair.get("evidence", ""),
            schema=pair["schema"],
            sql_a=pair["sql_a"],
            result_a=pair["result_a"],
            sql_b=pair["sql_b"],
            result_b=pair["result_b"],
        )

        prediction = selector.compare(prompt)
        if prediction == pair["label"]:
            correct += 1
        total += 1

    return correct / total * 100 if total > 0 else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--mode", default=None, help="Single mode to evaluate")
    parser.add_argument("--val_data", default="data/finetune/val_pairs.jsonl")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    val_pairs = []
    with jsonlines.open(args.val_data) as reader:
        for item in reader:
            val_pairs.append(item)

    logger.info(f"Loaded {len(val_pairs)} validation pairs")

    modes = ([args.mode] if args.mode
             else ["zeroshot_gemini", "zeroshot_claude", "finetuned_gemma",
                    "finetuned_flash", "finetuned_qwen"])

    results = {}
    for mode in modes:
        logger.info(f"Evaluating: {mode}")
        try:
            acc = evaluate_mode(mode, config, val_pairs)
            results[mode] = acc
            logger.info(f"  {mode}: {acc:.2f}%")
        except Exception as e:
            logger.error(f"  {mode} failed: {e}")
            results[mode] = None

    # Save results
    os.makedirs(config.get("output_dir", "results/"), exist_ok=True)
    output_path = os.path.join(
        config.get("output_dir", "results/"), "selector_comparison.json"
    )
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()
