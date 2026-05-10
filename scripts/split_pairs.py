#!/usr/bin/env python3
"""Split selector pairs into train/val without question leakage."""
from pathlib import Path

import jsonlines

from src.logger import get_logger
from src.pair_utils import split_pairs_by_question

logger = get_logger(__name__)


def load_pairs(path: Path) -> list:
    with jsonlines.open(path) as reader:
        return list(reader)
def write_pairs(path: Path, pairs: list):
    with jsonlines.open(path, "w") as writer:
        for pair in pairs:
            writer.write(pair)


def main():
    finetune_dir = Path("data/finetune")
    raw_path = finetune_dir / "raw_pairs.jsonl"
    train_path = finetune_dir / "train_pairs.jsonl"
    val_path = finetune_dir / "val_pairs.jsonl"

    pairs = load_pairs(raw_path)
    train_pairs, val_pairs = split_pairs_by_question(pairs)
    write_pairs(train_path, train_pairs)
    write_pairs(val_path, val_pairs)
    logger.info(f"Train: {len(train_pairs)}, Val: {len(val_pairs)}")


if __name__ == "__main__":
    main()
