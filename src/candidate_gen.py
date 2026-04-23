"""Candidate Generation — Stage 3 of CHASE-SQL pipeline.

Three strategies: DC-CoT, QP-CoT, OS-ICL. Each generates 7 candidates.
Combined upper bound: 82.79% (paper Section 3.1).
"""

import json
import random
import re

from src.logger import get_logger, log_stage
from src.llm import LLM

logger = get_logger(__name__)

DC_PROMPT = """\
You are a SQL expert. Decompose the question into sub-questions using pseudo-SQL,
write SQL for each sub-question, then combine them into the final query.

Here are examples:

Example 1:
Question: What is the average salary of employees in the Engineering department?
Evidence: Engineering department
Step 1 - Sub-questions with pseudo-SQL:
  Q1: Find the dept_id for Engineering -> SELECT dept_id FROM departments WHERE name = 'Engineering'
  Q2: Find average salary for that dept_id -> SELECT AVG(salary) FROM employees WHERE dept_id = (Q1)
Step 2 - SQL per sub-question:
  SQL1: SELECT dept_id FROM departments WHERE name = 'Engineering'
  SQL2: SELECT AVG(salary) FROM employees WHERE dept_id = (SELECT dept_id FROM departments WHERE name = 'Engineering')
Step 3 - Combined SQL:
  SELECT AVG(salary) FROM employees WHERE dept_id = (SELECT dept_id FROM departments WHERE name = 'Engineering')
Final SQL: SELECT AVG(salary) FROM employees WHERE dept_id = (SELECT dept_id FROM departments WHERE name = 'Engineering')

Example 2:
Question: List the names of departments that have more than 2 employees, along with the count.
Evidence:
Step 1 - Sub-questions with pseudo-SQL:
  Q1: Count employees per department -> SELECT dept_id, COUNT(*) FROM employees GROUP BY dept_id HAVING COUNT(*) > 2
  Q2: Get department names for those dept_ids -> JOIN with departments
Step 2 - SQL per sub-question:
  SQL1: SELECT dept_id, COUNT(*) as cnt FROM employees GROUP BY dept_id HAVING cnt > 2
  SQL2: SELECT d.name, COUNT(*) as cnt FROM employees e JOIN departments d ON e.dept_id = d.dept_id GROUP BY d.name HAVING cnt > 2
Step 3 - Combined SQL:
  SELECT d.name, COUNT(*) as cnt FROM employees e JOIN departments d ON e.dept_id = d.dept_id GROUP BY d.name HAVING cnt > 2
Final SQL: SELECT d.name, COUNT(*) as cnt FROM employees e JOIN departments d ON e.dept_id = d.dept_id GROUP BY d.name HAVING cnt > 2

Now solve:
Question: {question}
Evidence: {evidence}
Schema: {linked_schema}
Hint values: {retrieved_values}

Step 1 - Sub-questions with pseudo-SQL:
Step 2 - SQL per sub-question (sequential, later steps may reference earlier results):
Step 3 - Combined SQL:

Return only the final SQL query after "Final SQL:". No markdown."""

QP_PROMPT = """\
You are a database engine. Reason through query execution in 3 steps before writing SQL:
1. Identify and locate the relevant tables needed for the question
2. Perform operations: counting, filtering, matching between tables
3. Deliver the result: select the appropriate output columns to return

Here are examples:

Example 1:
Question: How many employees earn more than 85000?
Evidence:
Step 1 - Relevant tables: employees (contains salary data)
Step 2 - Operations: filter employees WHERE salary > 85000, then COUNT
Step 3 - Output columns: COUNT(*)
Final SQL: SELECT COUNT(*) FROM employees WHERE salary > 85000

Example 2:
Question: What are the names and locations of departments that have at least one employee?
Evidence:
Step 1 - Relevant tables: departments (name, location), employees (dept_id for JOIN)
Step 2 - Operations: JOIN departments with employees on dept_id, filter to departments with employees using DISTINCT
Step 3 - Output columns: departments.name, departments.location
Final SQL: SELECT DISTINCT d.name, d.location FROM departments d JOIN employees e ON d.dept_id = e.dept_id

Now solve:
Question: {question}
Evidence: {evidence}
Schema: {linked_schema}
Hint values: {retrieved_values}

Step 1 - Relevant tables:
Step 2 - Operations (filter/join/aggregate):
Step 3 - Output columns:

Final SQL (no markdown):"""

OS_RF_PROMPT = """\
Generate 7 diverse SQL question-answer pairs that demonstrate different SQL features
(JOINs, aggregations, GROUP BY, subqueries, HAVING, ORDER BY, LIMIT, nested queries, CASE WHEN, etc.).
Use the schema below but focus on showcasing SQL feature variety.
Return JSON only: [{{"question": "...", "sql": "..."}}]

Schema: {schema}"""

OS_RT_PROMPT = """\
Generate 7 diverse SQL question-answer pairs that are specific to this database schema.
Use the actual table and column names from the schema below.
Return JSON only: [{{"question": "...", "sql": "..."}}]

Schema: {schema}"""

OS_FINAL_PROMPT = """\
Examples:
{few_shot_examples}

Now answer the following question using the same schema.
Question: {question}
Evidence: {evidence}
Schema: {linked_schema}
Hint values: {retrieved_values}

SQL (no markdown):"""


def extract_final_sql(response: str) -> str:
    """Extract SQL after 'Final SQL:' marker, or last SQL-like block."""
    # Try explicit marker first
    markers = ["Final SQL:", "final sql:", "FINAL SQL:"]
    for marker in markers:
        if marker in response:
            sql = response.split(marker, 1)[1].strip()
            # Take until next blank line or end
            sql = sql.split("\n\n")[0].strip()
            return sql

    # Fallback: extract last SELECT statement
    matches = re.findall(r'(SELECT\s.+?)(?:\n\n|$)', response, re.IGNORECASE | re.DOTALL)
    if matches:
        return matches[-1].strip()
    return ""


def extract_sql_from_response(response: str) -> str:
    """Extract SQL from response — handles various formats."""
    # Try Final SQL marker
    sql = extract_final_sql(response)
    if sql:
        return sql
    # Return the whole response stripped as fallback
    return response.strip()


def _shuffle_schema(linked_schema: str) -> str:
    """Shuffle table/column order in schema for diversity (paper Section 2.3)."""
    lines = linked_schema.split("\n")
    # Group by tables
    tables = []
    current = []
    for line in lines:
        if line.startswith("Table:") and current:
            tables.append(current)
            current = [line]
        else:
            current.append(line)
    if current:
        tables.append(current)

    # Shuffle table order
    random.shuffle(tables)

    # Shuffle columns within each table (skip first line which is "Table: xxx")
    for table_block in tables:
        if len(table_block) > 2:
            header = table_block[0]
            cols = table_block[1:]
            random.shuffle(cols)
            table_block[:] = [header] + cols

    return "\n".join(line for block in tables for line in block)


class CandidateGenerator:
    def __init__(self, config: dict, llm: LLM):
        self.config = config
        self.llm = llm
        self.n = config.get("num_candidates_per_strategy", 7)
        self.temperature = config.get("temperature", 0.8)

    def generate_all(self, question: str, evidence: str,
                     linked_schema: str, retrieved_values: str,
                     return_raw: bool = False):
        """Generate candidates using all 3 strategies, deduplicate, return list.

        If return_raw=True, returns (deduplicated, pre_dedup_all) so callers
        can compute oracle over the full unfiltered candidate set.
        """
        dc = self.generate_dc(question, evidence, linked_schema, retrieved_values)
        qp = self.generate_qp(question, evidence, linked_schema, retrieved_values)
        os_ = self.generate_os(question, evidence, linked_schema, retrieved_values)

        all_candidates = dc + qp + os_
        unique = self._deduplicate(all_candidates)

        log_stage(logger, "candidate_generation", {
            "dc_count": len(dc),
            "qp_count": len(qp),
            "os_count": len(os_),
            "num_candidates_raw": len(all_candidates),
            "num_candidates_after_dedup": len(unique),
        })

        if return_raw:
            return unique, all_candidates
        return unique

    def generate_dc(self, question, evidence, linked_schema, retrieved_values):
        """Divide and Conquer CoT — Algorithm 1 from paper."""
        candidates = []
        for _ in range(self.n):
            schema = _shuffle_schema(linked_schema)
            prompt = DC_PROMPT.format(
                question=question, evidence=evidence,
                linked_schema=schema, retrieved_values=retrieved_values,
            )
            response = self.llm.generate(prompt, temperature=self.temperature)
            sql = extract_final_sql(response)
            if sql:
                candidates.append(sql.strip())
        return candidates

    def generate_qp(self, question, evidence, linked_schema, retrieved_values):
        """Query Plan CoT — mirrors DB execution plan."""
        candidates = []
        for _ in range(self.n):
            schema = _shuffle_schema(linked_schema)
            prompt = QP_PROMPT.format(
                question=question, evidence=evidence,
                linked_schema=schema, retrieved_values=retrieved_values,
            )
            response = self.llm.generate(prompt, temperature=self.temperature)
            sql = extract_sql_from_response(response)
            if sql:
                candidates.append(sql.strip())
        return candidates

    def generate_os(self, question, evidence, linked_schema, retrieved_values):
        """Online Synthetic ICL — generates Rf+Rt examples then uses as few-shot."""
        # Generate examples ONCE per question
        rf_examples = self._generate_rf(linked_schema)
        rt_examples = self._generate_rt(linked_schema)
        few_shot_str = self._format_examples(rf_examples + rt_examples)

        candidates = []
        for _ in range(self.n):
            schema = _shuffle_schema(linked_schema)
            prompt = OS_FINAL_PROMPT.format(
                few_shot_examples=few_shot_str,
                question=question, evidence=evidence,
                linked_schema=schema, retrieved_values=retrieved_values,
            )
            response = self.llm.generate(prompt, temperature=self.temperature)
            sql = extract_sql_from_response(response)
            if sql:
                candidates.append(sql.strip())
        return candidates

    def _generate_rf(self, schema):
        prompt = OS_RF_PROMPT.format(schema=schema)
        response = self.llm.generate(prompt, temperature=0.7)
        try:
            return json.loads(response)
        except Exception:
            logger.warning("Failed to parse Rf examples")
            return []

    def _generate_rt(self, schema):
        prompt = OS_RT_PROMPT.format(schema=schema)
        response = self.llm.generate(prompt, temperature=0.7)
        try:
            return json.loads(response)
        except Exception:
            logger.warning("Failed to parse Rt examples")
            return []

    def _format_examples(self, examples):
        if not examples:
            return "No examples available."
        lines = []
        for i, ex in enumerate(examples, 1):
            q = ex.get("question", "")
            s = ex.get("sql", "")
            lines.append(f"Example {i}:\nQuestion: {q}\nSQL: {s}\n")
        return "\n".join(lines)

    def _deduplicate(self, candidates):
        seen = set()
        unique = []
        for sql in candidates:
            normalized = sql.strip().lower()
            if normalized not in seen:
                seen.add(normalized)
                unique.append(sql)
        return unique
