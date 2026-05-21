"""Selection Agent — Stage 5 of CHASE-SQL pipeline.

Pairwise binary comparison tournament. Both orderings tested per pair.
Skip pairs with identical execution results.
Paper impact: beats self-consistency by +4.17%, beats ranker by +7.50%.
"""

import json
import re

from src.logger import get_logger, log_stage
from src.db_utils import execute_sql
from src.selector_llm import SelectorLLM

logger = get_logger(__name__)

MAX_RESULT_PREVIEW_CHARS = 200
MAX_SCHEMA_PROMPT_CHARS = 12000


def _extract_tables_from_sql(sql: str) -> set:
    """Extract table names referenced in a SQL query."""
    tables = set()
    # Match FROM/JOIN table names (handles optional schema prefix)
    patterns = [
        r'\bFROM\s+"?(\w+)"?',
        r'\bJOIN\s+"?(\w+)"?',
        r'\bINTO\s+"?(\w+)"?',
        r'\bUPDATE\s+"?(\w+)"?',
    ]
    for pattern in patterns:
        tables.update(re.findall(pattern, sql, re.IGNORECASE))
    return tables


def _filter_schema_for_tables(linked_schema: str, tables: set) -> str:
    """Filter linked_schema string to only include specified tables.

    Paper Algorithm 3 line 6: construct Sp = union of schemas used by Qi and Qj.
    """
    if not tables:
        return linked_schema

    tables_lower = {t.lower() for t in tables}
    lines = linked_schema.split("\n")

    # Parse into blocks: table blocks + FK section
    table_blocks = []
    fk_lines = []
    current_block = []
    in_fk_section = False

    for line in lines:
        if line.startswith("Table:"):
            if current_block:
                table_blocks.append(current_block)
            current_block = [line]
            in_fk_section = False
        elif line.startswith("Foreign Keys:"):
            if current_block:
                table_blocks.append(current_block)
                current_block = []
            in_fk_section = True
        elif in_fk_section:
            fk_lines.append(line)
        else:
            current_block.append(line)

    if current_block and not in_fk_section:
        table_blocks.append(current_block)

    # Filter table blocks
    kept = []
    for block in table_blocks:
        header = block[0]
        # Extract table name from "Table: xxx"
        table_name = header.replace("Table:", "").strip()
        if table_name.lower() in tables_lower:
            kept.extend(block)

    # Filter FK lines to only those involving kept tables
    kept_fks = []
    for fk_line in fk_lines:
        # FK format: "  FK: tableA.col -> tableB.col"
        match = re.search(r'FK:\s*(\w+)\.\w+\s*->\s*(\w+)\.\w+', fk_line)
        if match:
            tbl_a, tbl_b = match.group(1), match.group(2)
            if tbl_a.lower() in tables_lower or tbl_b.lower() in tables_lower:
                kept_fks.append(fk_line)

    result = "\n".join(kept)
    if kept_fks:
        result += "\nForeign Keys:\n" + "\n".join(kept_fks)
    return result


def _trim_schema_for_prompt(linked_schema: str, max_chars: int = MAX_SCHEMA_PROMPT_CHARS) -> str:
    """Cap schema text to keep selector prompts under the local model limit."""
    if len(linked_schema) <= max_chars:
        return linked_schema
    marker = "\n...[schema truncated]...\n"
    head = linked_schema[: max_chars - len(marker)]
    return head + marker


def _preview_result_rows(result_key, max_chars: int = MAX_RESULT_PREVIEW_CHARS) -> str:
    """Serialize result preview compactly for the selector prompt."""
    preview = str(list(result_key)[:5])[:max_chars]
    return preview


SELECTION_PROMPT = """Given a question and two SQL queries, which one is more likely correct?
Answer with only the letter A or B. No explanation.

Question: {question}
Evidence: {evidence}
Schema: {linked_schema}

SQL A: {sql_a}
Result A (first 5 rows): {result_a}

SQL B: {sql_b}
Result B (first 5 rows): {result_b}"""


def tournament_select(candidates: list, question: str, evidence: str,
                      linked_schema: str, db_path: str,
                      selector: SelectorLLM) -> tuple:
    """Run pairwise tournament with clustering to select best candidate.

    Clusters candidates by execution result set before running the LLM
    tournament. Only one representative per cluster enters the tournament,
    which eliminates index-order bias on identical-result groups. Execution
    errors are tracked separately with None (not conflated with empty results)
    and can only win if every candidate failed.

    Returns (best_sql, winner_index).
    """
    n = len(candidates)
    if n == 0:
        return "", -1
    if n == 1:
        return candidates[0], 0

    # Execute all candidates. None = execution error (distinct from empty []).
    exec_results: dict = {}
    for i in range(n):
        res, _err = execute_sql(db_path, candidates[i], timeout=10)
        exec_results[i] = frozenset(map(tuple, res)) if res is not None else None

    # Cluster by result set. Errors go to a separate list.
    cluster_map: dict = {}
    error_indices: list = []
    for i in range(n):
        key = exec_results[i]
        if key is None:
            error_indices.append(i)
        else:
            if key not in cluster_map:
                cluster_map[key] = []
            cluster_map[key].append(i)

    # If every candidate errored, return the first one.
    if not cluster_map:
        log_stage(logger, "selection", {
            "num_candidates": n, "num_clusters": 0,
            "all_errors": True, "winner_idx": 0,
        })
        return candidates[0], 0

    # One representative per cluster (first index within each cluster).
    cluster_reps = [(key, indices[0]) for key, indices in cluster_map.items()]
    num_clusters = len(cluster_reps)

    if num_clusters == 1:
        winner_idx = cluster_reps[0][1]
        log_stage(logger, "selection", {
            "num_candidates": n, "num_clusters": 1,
            "num_error_candidates": len(error_indices),
            "winner_idx": winner_idx,
        })
        return candidates[winner_idx], winner_idx

    # Pairwise tournament among cluster representatives only.
    rep_scores: dict = {rep_idx: 0 for _, rep_idx in cluster_reps}
    num_compared = 0

    for ci in range(num_clusters):
        for cj in range(ci + 1, num_clusters):
            i = cluster_reps[ci][1]
            j = cluster_reps[cj][1]

            result_i_str = _preview_result_rows(exec_results[i])
            result_j_str = _preview_result_rows(exec_results[j])

            # Paper Algorithm 3 line 6: Sp = union of schemas for Qi and Qj
            pair_tables = (_extract_tables_from_sql(candidates[i])
                           | _extract_tables_from_sql(candidates[j]))
            pair_schema = (_filter_schema_for_tables(linked_schema, pair_tables)
                           if pair_tables else linked_schema)
            pair_schema = _trim_schema_for_prompt(pair_schema)

            # Ordering 1: i=A, j=B
            prompt_ab = SELECTION_PROMPT.format(
                question=question, evidence=evidence,
                linked_schema=pair_schema,
                sql_a=candidates[i], result_a=result_i_str,
                sql_b=candidates[j], result_b=result_j_str,
            )
            vote_ab = selector.compare(prompt_ab)

            # Ordering 2: j=A, i=B (eliminates positional bias)
            prompt_ba = SELECTION_PROMPT.format(
                question=question, evidence=evidence,
                linked_schema=pair_schema,
                sql_a=candidates[j], result_a=result_j_str,
                sql_b=candidates[i], result_b=result_i_str,
            )
            vote_ba = selector.compare(prompt_ba)

            if vote_ab == "A":
                rep_scores[i] += 1
            elif vote_ab == "B":
                rep_scores[j] += 1

            if vote_ba == "A":
                rep_scores[j] += 1
            elif vote_ba == "B":
                rep_scores[i] += 1

            num_compared += 1

    max_score = max(rep_scores.values())
    # Tie-break: cluster whose representative appeared first in cluster_map
    # (insertion order). This is still arbitrary but not biased toward the
    # globally lowest candidate index across all 21 candidates.
    winner_idx = next(
        rep_idx for _, rep_idx in cluster_reps
        if rep_scores[rep_idx] == max_score
    )

    log_stage(logger, "selection", {
        "num_candidates": n,
        "num_clusters": num_clusters,
        "num_error_candidates": len(error_indices),
        "num_pairs_compared": num_compared,
        "selector_mode": selector.mode,
        "winner_idx": winner_idx,
        "winner_score": max_score,
    })

    return candidates[winner_idx], winner_idx
