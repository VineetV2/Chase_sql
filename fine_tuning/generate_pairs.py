#!/usr/bin/env python3
"""Generate pairwise training data for selector fine-tuning.

Uses Gemini 1.5 Pro for generation (paper Section A.3).
Target: ~3,800 pairs from BIRD train split.
"""

import argparse
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml
import jsonlines

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.logger import get_logger
from src.llm import LLM
from src.db_utils import execute_sql, serialize_schema
from src.value_retrieval import ValueRetriever
from src.candidate_gen import CandidateGenerator
from src.query_fixer import fix_all_candidates
from src.pair_utils import execution_cluster_key, serialize_execution, split_pairs_by_question

logger = get_logger(__name__)


def cluster_by_result(candidates: list, db_path: str) -> dict:
    """Cluster candidates by execution result."""
    clusters = {}
    for sql in candidates:
        result, err = execute_sql(db_path, sql, timeout=10)
        key = execution_cluster_key(result, err)
        clusters.setdefault(key, []).append(sql)
    return clusters


def generate_pairs_for_question(question_data: dict, config: dict,
                                llm: LLM, db_root: str,
                                tables_json_path: str,
                                retriever: ValueRetriever = None) -> list:
    """Generate training pairs for a single question."""
    question = question_data["question"]
    db_id = question_data["db_id"]
    evidence = question_data.get("evidence", "")
    gold_sql = question_data.get("SQL", question_data.get("gold_sql", ""))

    db_path = os.path.join(db_root, db_id, f"{db_id}.sqlite")
    if not os.path.exists(db_path):
        return []

    try:
        full_schema = serialize_schema(db_path, tables_json_path)
        if retriever:
            retrieved = retriever.retrieve(question, evidence, db_id, full_schema)
        else:
            retrieved = {}
        retrieved_str = json.dumps(retrieved) if retrieved else "{}"

        generator = CandidateGenerator(config, llm)
        candidates = generator.generate_all(question, evidence,
                                            full_schema, retrieved_str)

        if not candidates:
            return []

        beta = config.get("query_fixer_max_attempts", 3)
        fixed = fix_all_candidates(candidates, question, evidence,
                                   full_schema, db_path, llm, beta)

    except Exception as e:
        logger.warning(f"Error generating candidates for {db_id}: {e}")
        return []

    # Cluster by execution result
    clusters = cluster_by_result(fixed, db_path)

    # Find correct cluster (matches gold SQL result)
    gold_result, gold_err = execute_sql(db_path, gold_sql, timeout=10)
    if gold_result is None:
        return []
    gold_key = execution_cluster_key(gold_result, gold_err)

    correct_sqls = clusters.get(gold_key, [])
    incorrect_sqls = []
    for key, sqls in clusters.items():
        if key != gold_key:
            incorrect_sqls.extend(sqls)

    if not incorrect_sqls:
        return []

    # If no correct candidate, include gold SQL as hint
    if not correct_sqls:
        correct_sqls = [gold_sql]

    # Generate pairs with both orderings
    pairs = []
    for correct_sql in correct_sqls:
        correct_result, correct_err = execute_sql(db_path, correct_sql, timeout=10)
        correct_exec = serialize_execution(correct_result, correct_err)

        sampled = random.sample(incorrect_sqls, min(3, len(incorrect_sqls)))

        for incorrect_sql in sampled:
            incorrect_result, incorrect_err = execute_sql(db_path, incorrect_sql, timeout=10)
            incorrect_exec = serialize_execution(incorrect_result, incorrect_err)

            # Correct as A
            pairs.append({
                "db_id": db_id,
                "question": question,
                "schema": full_schema,
                "evidence": evidence,
                "sql_a": correct_sql,
                "result_a": correct_exec["preview"],
                "result_a_status": correct_exec["status"],
                "result_a_error": correct_exec["error"],
                "result_a_is_empty": correct_exec["is_empty"],
                "sql_b": incorrect_sql,
                "result_b": incorrect_exec["preview"],
                "result_b_status": incorrect_exec["status"],
                "result_b_error": incorrect_exec["error"],
                "result_b_is_empty": incorrect_exec["is_empty"],
                "label": "A",
            })

            # Correct as B (flipped for balance)
            pairs.append({
                "db_id": db_id,
                "question": question,
                "schema": full_schema,
                "evidence": evidence,
                "sql_a": incorrect_sql,
                "result_a": incorrect_exec["preview"],
                "result_a_status": incorrect_exec["status"],
                "result_a_error": incorrect_exec["error"],
                "result_a_is_empty": incorrect_exec["is_empty"],
                "sql_b": correct_sql,
                "result_b": correct_exec["preview"],
                "result_b_status": correct_exec["status"],
                "result_b_error": correct_exec["error"],
                "result_b_is_empty": correct_exec["is_empty"],
                "label": "B",
            })

    return pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--output", default="data/finetune/raw_pairs.jsonl")
    parser.add_argument(
        "--generation_model",
        default=None,
        help="Override the generator model used to create selector pairs.",
    )
    parser.add_argument("--limit", type=int, default=0,
                        help="Process only first N questions (0 = all)")
    parser.add_argument("--workers", type=int, default=1,
                        help="Parallel workers for pair generation")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Default to the configured generator unless explicitly overridden.
    model = args.generation_model or config.get("generation_model", "gemini-1.5-pro")
    llm = LLM(model=model, config=config)
    if args.generation_model:
        logger.warning(
            "Overriding pair-generation model to %s. This deviates from the paper's "
            "Gemini-1.5-Pro training-pair setup.",
            args.generation_model,
        )

    # Create one shared retriever instance (lazy-loads embedding model)
    retriever = ValueRetriever(config, llm)

    train_path = config["train_data_path"]
    db_root = config["train_db_root"]
    tables_json_path = os.path.join(os.path.dirname(train_path), "tables.json")

    with open(train_path) as f:
        train_data = json.load(f)

    if args.limit > 0:
        train_data = train_data[:args.limit]

    logger.info(f"Processing {len(train_data)} training questions with {args.workers} workers")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    # Track which questions are already done (for resume after crash)
    done_file = args.output + ".done"
    done_indices = set()
    if os.path.exists(done_file):
        with open(done_file) as f:
            done_indices = {int(line.strip()) for line in f if line.strip()}
        logger.info(f"Resuming: {len(done_indices)} questions already completed")

    # Open output file in append mode for incremental writes
    pair_count = 0
    if os.path.exists(args.output):
        with jsonlines.open(args.output) as reader:
            pair_count = sum(1 for _ in reader)

    import threading
    write_lock = threading.Lock()

    def _process_and_write(item, idx):
        if idx in done_indices:
            return 0
        pairs = generate_pairs_for_question(item, config, llm, db_root,
                                            tables_json_path, retriever)
        if pairs:
            with write_lock:
                with jsonlines.open(args.output, "a") as writer:
                    for pair in pairs:
                        writer.write(pair)
                with open(done_file, "a") as f:
                    f.write(f"{idx}\n")
        else:
            with write_lock:
                with open(done_file, "a") as f:
                    f.write(f"{idx}\n")
        return len(pairs)

    # Filter indices only, don't copy data
    remaining = [i for i in range(len(train_data)) if i not in done_indices]
    logger.info(f"{len(remaining)} questions remaining")

    if args.workers <= 1:
        for i in remaining:
            n = _process_and_write(train_data[i], i)
            pair_count += n
            done_indices.add(i)
            if len(done_indices) % 50 == 0:
                logger.info(f"Done: {len(done_indices)}/{len(train_data)} | Pairs: {pair_count}")
    else:
        # Process in small batches to keep memory bounded
        batch_size = args.workers * 2
        executor = ThreadPoolExecutor(max_workers=args.workers)
        for batch_start in range(0, len(remaining), batch_size):
            batch_indices = remaining[batch_start:batch_start + batch_size]
            futures = {}
            for i in batch_indices:
                f = executor.submit(_process_and_write, train_data[i], i)
                futures[f] = i
            for future in as_completed(futures):
                idx = futures[future]
                try:
                    n = future.result()
                    pair_count += n
                    done_indices.add(idx)
                except Exception as e:
                    logger.warning(f"Question {idx} failed: {e}")
            # Explicit cleanup
            del futures
            logger.info(f"Done: {len(done_indices)}/{len(train_data)} | Pairs: {pair_count}")
        executor.shutdown(wait=False)

    logger.info(f"Total pairs: {pair_count}")
    if pair_count < 2000:
        logger.warning(f"Low pair count ({pair_count}). Paper reports ~3,800.")

    # Read all pairs and split 80/20 by question to avoid leakage.
    all_pairs = []
    with jsonlines.open(args.output) as reader:
        all_pairs = list(reader)

    train_pairs, val_pairs = split_pairs_by_question(all_pairs)

    train_out = os.path.join(os.path.dirname(args.output), "train_pairs.jsonl")
    val_out = os.path.join(os.path.dirname(args.output), "val_pairs.jsonl")

    with jsonlines.open(train_out, "w") as w:
        for p in train_pairs:
            w.write(p)
    with jsonlines.open(val_out, "w") as w:
        for p in val_pairs:
            w.write(p)

    logger.info(f"Train: {len(train_pairs)}, Val: {len(val_pairs)}")


if __name__ == "__main__":
    main()
