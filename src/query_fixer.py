"""Query Fixer — Stage 4 of CHASE-SQL pipeline.

Self-repair loop: beta=3 max attempts. Fixes errors AND empty results.
Paper impact: removing fixer drops accuracy by -3.78% (Table 7).
"""

from src.logger import get_logger, log_stage
from src.llm import strip_markdown
from src.db_utils import execute_sql

logger = get_logger(__name__)

FIX_PROMPT = """Fix the SQL query that produced an error. Return only corrected SQL, no explanation, no markdown.

Question: {question}
Evidence: {evidence}
Schema: {linked_schema}
SQL: {sql}
Error: {error}"""


def fix_candidate(sql: str, question: str, evidence: str, linked_schema: str,
                  db_path: str, llm, beta: int = 3):
    """Fix a single SQL candidate per Algorithm 4.

    Returns fixed_sql on success, or None if all beta attempts fail.
    """
    # Check if original SQL is already valid
    result, error = execute_sql(db_path, sql, timeout=10)
    if error is None and result is not None and len(result) > 0:
        return sql

    # Needs fixing — try up to beta attempts
    for attempt in range(beta):
        if error is not None:
            feedback = error
        elif result is not None and len(result) == 0:
            feedback = "Query returned empty result set. The query may need different conditions or table joins."
        else:
            feedback = "Query execution failed with unknown error."

        logger.info(f"Fix attempt {attempt + 1}/{beta}: {feedback[:100]}")

        fixed = llm.generate(FIX_PROMPT.format(
            question=question, evidence=evidence,
            linked_schema=linked_schema, sql=sql, error=feedback,
        ), temperature=0.0)
        sql = strip_markdown(fixed).strip()

        # Re-execute to check if fix succeeded (Algorithm 4 line 7-8)
        result, error = execute_sql(db_path, sql, timeout=10)
        if error is None and result is not None and len(result) > 0:
            return sql

    # All beta attempts exhausted — drop this candidate (Algorithm 4)
    logger.info(f"Candidate dropped after {beta} failed fix attempts")
    return None


def fix_all_candidates(candidates: list, question: str, evidence: str,
                       linked_schema: str, db_path: str, llm,
                       beta: int = 3) -> list:
    """Fix all candidates. Drops candidates that fail all attempts (Algorithm 4)."""
    fixed = []
    num_dropped = 0

    for sql in candidates:
        result = fix_candidate(
            sql, question, evidence, linked_schema, db_path, llm, beta
        )
        if result is not None:
            fixed.append(result)
        else:
            num_dropped += 1

    log_stage(logger, "query_fixer", {
        "num_input": len(candidates),
        "num_fixed": len(fixed),
        "num_dropped": num_dropped,
    })
    return fixed
