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
    """Run pairwise tournament to select best candidate.

    Returns (best_sql, winner_index).
    """
    n = len(candidates)
    if n == 0:
        return "", -1
    if n == 1:
        return candidates[0], 0

    scores = {i: 0 for i in range(n)}

    # Execute all candidates and cache results
    results = {}
    for i in range(n):
        res, err = execute_sql(db_path, candidates[i], timeout=10)
        if res is not None:
            results[i] = frozenset(map(tuple, res))
        else:
            results[i] = frozenset()

    num_compared = 0
    num_skipped = 0

    # Pairwise comparison
    for i in range(n):
        for j in range(i + 1, n):
            # Skip pairs with identical result sets
            if results[i] == results[j]:
                scores[i] += 1  # Algorithm 3 line 4: w = i (first index wins)
                num_skipped += 1
                continue

            num_compared += 1

            result_i_str = str(list(results[i])[:5])[:500]
            result_j_str = str(list(results[j])[:5])[:500]

            # Paper Algorithm 3 line 6: Sp = union of schemas for Qi and Qj
            pair_tables = (_extract_tables_from_sql(candidates[i])
                           | _extract_tables_from_sql(candidates[j]))
            pair_schema = (_filter_schema_for_tables(linked_schema, pair_tables)
                           if pair_tables else linked_schema)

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

            # Tally votes
            if vote_ab == "A":
                scores[i] += 1
            elif vote_ab == "B":
                scores[j] += 1

            if vote_ba == "A":
                scores[j] += 1
            elif vote_ba == "B":
                scores[i] += 1

    # Find winner — tie-break: first candidate (arbitrary, per paper Section 2.5)
    max_score = max(scores.values())
    winner_idx = next(i for i, s in scores.items() if s == max_score)

    log_stage(logger, "selection", {
        "num_candidates": n,
        "num_pairs_compared": num_compared,
        "num_pairs_skipped_identical": num_skipped,
        "selector_mode": selector.mode,
        "winner_idx": winner_idx,
        "winner_score": max_score,
    })

    return candidates[winner_idx], winner_idx
