"""Utilities for selector pair generation and splitting."""

import random


def safe_result_key(result):
    """Convert SQL result to a hashable key, handling mixed types."""
    try:
        return frozenset(sorted(map(tuple, result)))
    except TypeError:
        return frozenset(sorted(map(tuple, result), key=str))


def execution_cluster_key(result, err):
    """Cluster empty results separately from execution errors."""
    if err is not None:
        return ("error", err)
    return ("result", safe_result_key(result))


def serialize_execution(result, err) -> dict:
    """Preserve execution metadata for selector training."""
    preview = result[:5] if result is not None else []
    return {
        "preview": str(preview),
        "status": "error" if err is not None else "ok",
        "error": err or "",
        "is_empty": err is None and result == [],
    }


def split_pairs_by_question(pairs: list, seed: int = 42, train_ratio: float = 0.8):
    question_groups = {}
    for pair in pairs:
        question_groups.setdefault(pair["question"], []).append(pair)

    questions = list(question_groups)
    random.Random(seed).shuffle(questions)
    split_idx = int(len(questions) * train_ratio)
    train_questions = set(questions[:split_idx])

    train_pairs = []
    val_pairs = []
    for question, grouped_pairs in question_groups.items():
        if question in train_questions:
            train_pairs.extend(grouped_pairs)
        else:
            val_pairs.extend(grouped_pairs)
    return train_pairs, val_pairs
