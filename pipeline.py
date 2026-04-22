"""CHASE-SQL Pipeline — orchestrates all 4 stages per paper Section 2.1."""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import yaml

from src.logger import get_logger, log_stage
from src.llm import LLM
from src.db_utils import execute_sql, serialize_schema
from src.value_retrieval import ValueRetriever
from src.candidate_gen import CandidateGenerator
from src.query_fixer import fix_all_candidates
from src.selection import tournament_select
from src.selector_llm import SelectorLLM

logger = get_logger(__name__)


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def _get_db_path(config: dict, db_id: str, split: str = "dev") -> str:
    db_root = config.get(f"{split}_db_root", config.get("dev_db_root"))
    return os.path.join(db_root, db_id, f"{db_id}.sqlite")


def _get_tables_json_path(config: dict, split: str = "dev") -> str:
    data_path = config.get(f"{split}_data_path", config.get("dev_data_path"))
    return os.path.join(os.path.dirname(data_path), "tables.json")


def run(question: str, db_id: str, db_path: str, evidence: str = "",
        config: dict = None, tables_json_path: str = None,
        split: str = "dev", **kwargs) -> dict:
    """Run the full CHASE-SQL pipeline on a single question.

    Returns dict with: predicted_sql, candidates, selected_idx,
                       retrieved_values, linked_schema, latency_ms
    """
    if config is None:
        config = load_config()

    if tables_json_path is None:
        tables_json_path = _get_tables_json_path(config, split)

    start = time.time()

    # Initialize LLM
    llm = LLM(config["generation_model"], config)

    # Stage 1 — Value Retrieval
    retriever = ValueRetriever(config, llm)
    full_schema_str = serialize_schema(db_path, tables_json_path)
    retrieved_values = retriever.retrieve(question, evidence, db_id, full_schema_str)

    # Format retrieved values for prompts
    retrieved_str = json.dumps(retrieved_values, indent=2) if retrieved_values else "{}"

    # Stage 2 — Candidate Generation (full schema per paper Section 2.1)
    generator = CandidateGenerator(config, llm)
    candidates = generator.generate_all(question, evidence, full_schema_str, retrieved_str)

    if not candidates:
        logger.warning("No candidates generated")
        return {
            "predicted_sql": "",
            "candidates": [],
            "selected_idx": -1,
            "retrieved_values": retrieved_values,
            "schema": full_schema_str,
            "latency_ms": int((time.time() - start) * 1000),
        }

    # Stage 3 — Query Fixer
    beta = config.get("query_fixer_max_attempts", 3)
    fixed_candidates = fix_all_candidates(
        candidates, question, evidence, full_schema_str, db_path, llm, beta
    )

    # Stage 4 — Selection
    selector = kwargs.get("_selector") or SelectorLLM(config.get("selector_mode", "zeroshot_gemini"), config)
    best_sql, winner_idx = tournament_select(
        fixed_candidates, question, evidence, full_schema_str, db_path, selector
    )

    latency_ms = int((time.time() - start) * 1000)

    log_stage(logger, "pipeline_complete", {
        "question": question[:100],
        "db_id": db_id,
        "predicted_sql": best_sql[:200],
        "num_candidates": len(fixed_candidates),
        "selected_idx": winner_idx,
        "latency_ms": latency_ms,
    })

    return {
        "predicted_sql": best_sql,
        "candidates": fixed_candidates,
        "selected_idx": winner_idx,
        "retrieved_values": retrieved_values,
        "schema": full_schema_str,
        "latency_ms": latency_ms,
    }


def run_batch(questions: list, config: dict = None, split: str = "dev") -> list:
    """Run pipeline on a batch of questions using ThreadPoolExecutor.

    Each item: {"question", "db_id", "evidence", optionally "db_path"}
    """
    if config is None:
        config = load_config()

    max_workers = config.get("batch_workers", 4)
    results = [None] * len(questions)

    # Share selector across batch to avoid reloading model per question
    selector = SelectorLLM(config.get("selector_mode", "zeroshot_gemini"), config)

    def _process(idx, item):
        db_id = item["db_id"]
        db_path = item.get("db_path", _get_db_path(config, db_id, split))
        tables_json_path = _get_tables_json_path(config, split)
        return idx, run(
            question=item["question"],
            db_id=db_id,
            db_path=db_path,
            evidence=item.get("evidence", ""),
            config=config,
            tables_json_path=tables_json_path,
            split=split,
            _selector=selector,
        )

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(_process, i, q)
            for i, q in enumerate(questions)
        ]
        for future in as_completed(futures):
            idx, result = future.result()
            results[idx] = result

    return results
