#!/usr/bin/env python3
"""Evaluate CHASE-SQL pipeline on BIRD benchmark.

Two-phase mode:
  --phase generate  Run stages 1-3 (value retrieval, candidate gen, query fixer).
                    Saves candidates to results/candidates_{split}.json.
                    Requires vLLM running for the generation model.

  --phase select    Run stage 4 (selection) on saved candidates.
                    Requires Qwen selector loaded (no vLLM needed).

  --phase all       Run all 4 stages end-to-end (default).
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.logger import get_logger
from src.db_utils import execute_sql, serialize_schema
from src.value_retrieval import ValueRetriever
from src.candidate_gen import CandidateGenerator
from src.query_fixer import fix_all_candidates
from src.selection import tournament_select
from src.llm import LLM
from pipeline import load_config

logger = get_logger(__name__)


def _sort_rows(rows: list) -> list:
    """Sort result rows in a NULL-safe way.

    Python 3 raises TypeError when comparing tuples that contain None
    (SQLite NULL) with non-None values.  Converting each value to its
    string representation avoids the error and still produces a stable,
    order-independent comparison.
    """
    return sorted(str(v) for v in rows)


def execution_accuracy(predicted_sql: str, gold_sql: str, db_path: str) -> int:
    pred_result, _ = execute_sql(db_path, predicted_sql, timeout=30)
    gold_result, _ = execute_sql(db_path, gold_sql, timeout=30)
    if pred_result is None or gold_result is None:
        return 0
    return int(_sort_rows(pred_result) == _sort_rows(gold_result))


def oracle_accuracy(candidates: list, gold_sql: str, db_path: str) -> tuple:
    """Check whether any candidate matches the gold result.

    Returns (any_correct: bool, correct_flags: list[bool]).
    Handles None execution results correctly — a candidate that errors out
    is only correct if the gold SQL also errors out (rare but possible).
    """
    gold_result, _ = execute_sql(db_path, gold_sql, timeout=30)
    correct_flags = []
    for sql in candidates:
        pred_result, _ = execute_sql(db_path, sql, timeout=30)
        if pred_result is None and gold_result is None:
            correct_flags.append(True)
        elif pred_result is None or gold_result is None:
            correct_flags.append(False)
        else:
            correct_flags.append(_sort_rows(pred_result) == _sort_rows(gold_result))
    return any(correct_flags), correct_flags


def _load_checkpoint(path: str) -> dict:
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
        logger.info(f"Resuming from checkpoint: {len(data)} questions already done")
        return {int(k): v for k, v in data.items()}
    return {}


def _save_checkpoint(path: str, completed: dict, lock: Lock):
    with lock:
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(completed, f)
        os.replace(tmp, path)


def _is_local_generation_model(model_name: str) -> bool:
    return bool(model_name) and model_name.startswith("local:")


def validate_runtime_config(config: dict, phase: str, selector_mode: str):
    """Reject runtime combinations that are known to OOM on shared GPUs."""
    generation_model = config.get("generation_model", "")
    if (
        phase == "all"
        and _is_local_generation_model(generation_model)
        and selector_mode == "finetuned_qwen"
    ):
        raise ValueError(
            "Unsafe runtime combination: local generation model + finetuned_qwen "
            "selector in --phase all can OOM because both models are loaded in the "
            "same run. Use --phase generate first, stop the vLLM server, then run "
            "--phase select --selector_mode finetuned_qwen."
        )


# ---------------------------------------------------------------------------
# Phase 1 — Generate candidates (stages 1-3), save to disk
# ---------------------------------------------------------------------------

def run_generate_phase(questions, config, db_root, tables_json_path,
                       split, candidates_path, resume):
    completed = _load_checkpoint(candidates_path + ".ckpt") if resume else {}
    lock = Lock()
    n = len(questions)
    llm = LLM(config["generation_model"], config)
    beta = config.get("query_fixer_max_attempts", 3)

    def _generate_one(idx, item):
        if idx in completed:
            return idx, completed[idx]

        question = item["question"]
        db_id = item["db_id"]
        evidence = item.get("evidence", "")
        gold_sql = item.get("SQL", item.get("gold_sql", item.get("query", "")))
        difficulty = item.get("difficulty", "unknown")
        db_path = os.path.join(db_root, db_id, f"{db_id}.sqlite")

        try:
            full_schema = serialize_schema(db_path, tables_json_path)
            retriever = ValueRetriever(config, llm)
            retrieved = retriever.retrieve(question, evidence, db_id, full_schema)
            retrieved_str = json.dumps(retrieved, indent=2) if retrieved else "{}"

            generator = CandidateGenerator(config, llm)
            # return_raw=True gives (deduplicated, pre_dedup_all)
            deduped_candidates, raw_candidates = generator.generate_all(
                question, evidence, full_schema, retrieved_str, return_raw=True
            )

            fixed = fix_all_candidates(
                deduped_candidates, question, evidence, full_schema, db_path, llm, beta
            )
        except Exception as e:
            logger.error(f"Error generating candidates for question {idx}: {e}")
            raw_candidates = []
            fixed = []
            full_schema = ""

        record = {
            "idx": idx,
            "question_id": item.get("question_id", idx),
            "question": question,
            "db_id": db_id,
            "evidence": evidence,
            "gold_sql": gold_sql,
            "difficulty": difficulty,
            "db_path": db_path,
            "raw_candidates": raw_candidates,   # true pre-dedup pre-fixer (professor's "21")
            "candidates": fixed,                 # post-dedup post-fixer survivors
            "schema": full_schema,
        }

        with lock:
            completed[idx] = record
        _save_checkpoint(candidates_path + ".ckpt", completed, lock)
        return idx, record

    max_workers = config.get("batch_workers", 4)
    logger.info(f"GENERATE PHASE: {n} questions, {max_workers} workers")
    logger.info(f"Candidates will be saved to: {candidates_path}")

    results = [completed.get(i) for i in range(n)]
    pending = [i for i in range(n) if i not in completed]

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_generate_one, i, questions[i]) for i in pending]
        for future in as_completed(futures):
            idx, record = future.result()
            results[idx] = record
            done = sum(1 for r in results if r is not None)
            logger.info(
                f"[{done}/{n}] {record['db_id']}: "
                f"{len(record['candidates'])} candidates generated"
            )

    with open(candidates_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Candidates saved to {candidates_path}")

    if os.path.exists(candidates_path + ".ckpt"):
        os.remove(candidates_path + ".ckpt")


# ---------------------------------------------------------------------------
# Phase 2 — Select best candidate (stage 4), uses saved candidates
# ---------------------------------------------------------------------------

def run_select_phase(config, candidates_path, output_path, selector_mode, resume):
    if not os.path.exists(candidates_path):
        raise FileNotFoundError(
            f"Candidates file not found: {candidates_path}\n"
            "Run --phase generate first."
        )

    with open(candidates_path) as f:
        records = json.load(f)

    checkpoint_path = output_path.replace(".json", "_checkpoint.json")
    completed = _load_checkpoint(checkpoint_path) if resume else {}
    lock = Lock()
    n = len(records)

    from src.selector_llm import SelectorLLM
    selector = SelectorLLM(selector_mode, config)

    correct = sum(1 for r in completed.values() if r["correct"])
    oracle_raw21 = sum(1 for r in completed.values() if r.get("oracle_raw21"))
    oracle_fixed = sum(1 for r in completed.values() if r.get("oracle_fixed"))
    total = len(completed)
    difficulty_stats = {"simple": [0, 0], "moderate": [0, 0], "challenging": [0, 0]}
    oracle_raw_stats = {"simple": [0, 0], "moderate": [0, 0], "challenging": [0, 0]}
    oracle_fixed_stats = {"simple": [0, 0], "moderate": [0, 0], "challenging": [0, 0]}
    for r in completed.values():
        d = r.get("difficulty", "unknown")
        if d in difficulty_stats:
            difficulty_stats[d][0] += r["correct"]
            difficulty_stats[d][1] += 1
            oracle_raw_stats[d][0] += r.get("oracle_raw21", 0)
            oracle_raw_stats[d][1] += 1
            oracle_fixed_stats[d][0] += r.get("oracle_fixed", 0)
            oracle_fixed_stats[d][1] += 1

    stats_lock = Lock()
    results = [completed.get(i) for i in range(n)]

    def _select_one(idx, record):
        if idx in completed:
            return idx, completed[idx]

        raw_candidates = record.get("raw_candidates", [])
        candidates = record.get("candidates", [])
        question = record["question"]
        evidence = record["evidence"]
        db_path = record["db_path"]
        gold_sql = record["gold_sql"]
        difficulty = record["difficulty"]
        schema = record.get("schema", "")

        # Oracle over raw 21 (professor's strict best-of-all requirement)
        raw_oracle, raw_flags = oracle_accuracy(raw_candidates, gold_sql, db_path)
        # Oracle over post-fixer survivors
        fixed_oracle, fixed_flags = oracle_accuracy(candidates, gold_sql, db_path)

        try:
            if not candidates:
                predicted_sql = ""
            elif len(candidates) == 1:
                predicted_sql = candidates[0]
            else:
                predicted_sql, _ = tournament_select(
                    candidates, question, evidence, schema, db_path, selector
                )
            ex = execution_accuracy(predicted_sql, gold_sql, db_path)
        except Exception as e:
            logger.error(f"Error selecting for question {idx}: {e}")
            predicted_sql = candidates[0] if candidates else ""
            ex = 0

        result = {
            "question_id": record.get("question_id", idx),
            "question": question,
            "db_id": record["db_id"],
            "gold_sql": gold_sql,
            "predicted_sql": predicted_sql,
            "correct": ex,
            "oracle_raw21": int(raw_oracle),           # best-of-all-21 (pre-fixer)
            "oracle_fixed": int(fixed_oracle),          # best-of-survivors (post-fixer)
            "raw_candidate_correct_flags": raw_flags,
            "fixed_candidate_correct_flags": fixed_flags,
            "num_raw_candidates": len(raw_candidates),
            "num_fixed_candidates": len(candidates),
            "difficulty": difficulty,
        }

        with lock:
            completed[idx] = result
        _save_checkpoint(checkpoint_path, completed, lock)
        return idx, result

    max_workers = config.get("batch_workers", 1)
    logger.info(f"SELECT PHASE: {n} questions ({len(completed)} skipped), {max_workers} workers")

    pending = [i for i in range(n) if i not in completed]

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_select_one, i, records[i]) for i in pending]
        for future in as_completed(futures):
            idx, result = future.result()
            results[idx] = result
            ex = result["correct"]
            r21 = result["oracle_raw21"]
            rfx = result["oracle_fixed"]
            difficulty = result["difficulty"]

            with stats_lock:
                correct += ex
                oracle_raw21 += r21
                oracle_fixed += rfx
                total += 1
                if difficulty in difficulty_stats:
                    difficulty_stats[difficulty][0] += ex
                    difficulty_stats[difficulty][1] += 1
                    oracle_raw_stats[difficulty][0] += r21
                    oracle_raw_stats[difficulty][1] += 1
                    oracle_fixed_stats[difficulty][0] += rfx
                    oracle_fixed_stats[difficulty][1] += 1
                running_ex = correct / total * 100
                running_raw = oracle_raw21 / total * 100
                done = total

            logger.info(
                f"[{done}/{n}] {result['db_id']}: "
                f"{'CORRECT' if ex else 'WRONG'} | "
                f"EX: {running_ex:.2f}% | Oracle-21: {running_raw:.2f}%"
            )

    overall_acc = correct / total * 100 if total > 0 else 0
    overall_raw21 = oracle_raw21 / total * 100 if total > 0 else 0
    overall_fixed = oracle_fixed / total * 100 if total > 0 else 0
    logger.info(f"\n{'='*60}")
    logger.info(f"Overall EX Accuracy:          {overall_acc:.2f}% ({correct}/{total})")
    logger.info(f"Oracle best-of-21 (pre-fixer): {overall_raw21:.2f}% ({oracle_raw21}/{total})")
    logger.info(f"Oracle best-of-fixed (post-fixer): {overall_fixed:.2f}% ({oracle_fixed}/{total})")
    logger.info(f"Selector mode: {selector_mode}")
    logger.info(f"Fixer drop gap (raw21 - fixed oracle): {overall_raw21 - overall_fixed:.2f}%")
    logger.info(f"Selection gap  (fixed oracle - EX):    {overall_fixed - overall_acc:.2f}%")
    for diff in ("simple", "moderate", "challenging"):
        c, t = difficulty_stats[diff]
        rc = oracle_raw_stats[diff][0]
        fc = oracle_fixed_stats[diff][0]
        if t > 0:
            logger.info(
                f"  {diff}: EX {c/t*100:.2f}% | Oracle-21 {rc/t*100:.2f}%"
                f" | Oracle-fixed {fc/t*100:.2f}% ({c}/{t})"
            )

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved to {output_path}")

    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)


# ---------------------------------------------------------------------------
# Phase all — end-to-end (original behaviour)
# ---------------------------------------------------------------------------

def run_all_phase(questions, config, db_root, tables_json_path,
                  split, output_path, selector_mode, resume):
    from pipeline import run
    checkpoint_path = output_path.replace(".json", "_checkpoint.json")
    completed = _load_checkpoint(checkpoint_path) if resume else {}
    checkpoint_lock = Lock()

    from src.selector_llm import SelectorLLM
    selector = SelectorLLM(selector_mode, config)

    n = len(questions)
    results = [completed.get(i) for i in range(n)]
    stats_lock = Lock()
    correct = sum(1 for r in results if r and r["correct"])
    total = sum(1 for r in results if r is not None)
    difficulty_stats = {"simple": [0, 0], "moderate": [0, 0], "challenging": [0, 0]}
    for r in results:
        if r:
            d = r.get("difficulty", "unknown")
            if d in difficulty_stats:
                difficulty_stats[d][0] += r["correct"]
                difficulty_stats[d][1] += 1

    def _process_one(idx, item):
        if idx in completed:
            return idx, completed[idx]

        question = item["question"]
        db_id = item["db_id"]
        evidence = item.get("evidence", "")
        gold_sql = item.get("SQL", item.get("gold_sql", item.get("query", "")))
        difficulty = item.get("difficulty", "unknown")
        db_path = os.path.join(db_root, db_id, f"{db_id}.sqlite")

        try:
            output = run(
                question=question, db_id=db_id, db_path=db_path,
                evidence=evidence, config=config,
                tables_json_path=tables_json_path,
                split=split, _selector=selector,
            )
            predicted_sql = output["predicted_sql"]
            ex = execution_accuracy(predicted_sql, gold_sql, db_path)
        except Exception as e:
            logger.error(f"Error on question {idx}: {e}")
            predicted_sql = ""
            ex = 0

        result = {
            "question_id": item.get("question_id", idx),
            "question": question, "db_id": db_id,
            "gold_sql": gold_sql, "predicted_sql": predicted_sql,
            "correct": ex, "difficulty": difficulty,
        }
        with checkpoint_lock:
            completed[idx] = result
        _save_checkpoint(checkpoint_path, completed, checkpoint_lock)
        return idx, result

    max_workers = config.get("batch_workers", 1)
    logger.info(f"Running {n} questions ({len(completed)} skipped) with {max_workers} workers")
    pending = [i for i in range(n) if i not in completed]

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_process_one, i, questions[i]) for i in pending]
        for future in as_completed(futures):
            idx, result = future.result()
            results[idx] = result
            with stats_lock:
                correct += result["correct"]
                total += 1
                if result["difficulty"] in difficulty_stats:
                    difficulty_stats[result["difficulty"]][0] += result["correct"]
                    difficulty_stats[result["difficulty"]][1] += 1
                running_ex = correct / total * 100
                done = total
            logger.info(
                f"[{done}/{n}] {result['db_id']}: "
                f"{'CORRECT' if result['correct'] else 'WRONG'} | Running EX: {running_ex:.2f}%"
            )

    overall_acc = correct / total * 100 if total > 0 else 0
    logger.info(f"\n{'='*60}")
    logger.info(f"Overall EX Accuracy: {overall_acc:.2f}% ({correct}/{total})")
    logger.info(f"Selector mode: {selector_mode}")
    for diff, (c, t) in difficulty_stats.items():
        if t > 0:
            logger.info(f"  {diff}: {c/t*100:.2f}% ({c}/{t})")

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved to {output_path}")
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Evaluate CHASE-SQL on BIRD")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--split", choices=["dev"], default="dev")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--selector_mode", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--phase", choices=["generate", "select", "all"],
                        default="all",
                        help="generate=stages 1-3 only, select=stage 4 only, all=end-to-end")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.selector_mode:
        config["selector_mode"] = args.selector_mode
    selector_mode = config.get("selector_mode", "finetuned_qwen")
    validate_runtime_config(config, args.phase, selector_mode)

    os.makedirs(config.get("output_dir", "results/"), exist_ok=True)
    candidates_path = os.path.join(
        config.get("output_dir", "results/"),
        f"candidates_{args.split}.json"
    )
    output_path = os.path.join(
        config.get("output_dir", "results/"),
        f"{args.split}_predictions_{selector_mode}.json"
    )

    if args.phase == "select":
        run_select_phase(config, candidates_path, output_path, selector_mode, args.resume)
        return

    # Need questions for generate and all phases
    data_path = config.get(f"{args.split}_data_path")
    with open(data_path) as f:
        questions = json.load(f)
    if args.limit > 0:
        questions = questions[:args.limit]

    db_root = config.get(f"{args.split}_db_root")
    tables_json_path = os.path.join(os.path.dirname(data_path), "tables.json")

    if args.phase == "generate":
        run_generate_phase(
            questions, config, db_root, tables_json_path,
            args.split, candidates_path, args.resume
        )
    else:
        run_all_phase(
            questions, config, db_root, tables_json_path,
            args.split, output_path, selector_mode, args.resume
        )


if __name__ == "__main__":
    main()
