"""Schema Linking — Stage 2 of CHASE-SQL pipeline."""

import json

from src.logger import get_logger, log_stage
from src.llm import LLM
from src.db_utils import get_schema, build_linked_schema_string

logger = get_logger(__name__)

SCHEMA_LINKING_PROMPT = """You are a database expert. Identify ONLY the tables and columns needed to answer the question.

Question: {question}
Evidence: {evidence}
Retrieved values: {retrieved_values}
Full schema: {full_schema}

Return JSON only, no explanation:
{{"relevant_tables": ["t1", "t2"], "relevant_columns": {{"t1": ["col1", "col2"], "t2": ["col3"]}}}}"""


class SchemaLinker:
    def __init__(self, config: dict, llm: LLM):
        self.config = config
        self.llm = llm

    def link(self, question: str, evidence: str, retrieved_values: dict,
             full_schema_str: str, db_path: str, tables_json_path: str) -> dict:
        """Identify relevant tables and columns.

        Returns dict with 'relevant_tables', 'relevant_columns', 'linked_schema_str'.
        """
        retrieved_str = json.dumps(retrieved_values, indent=2) if retrieved_values else "{}"

        prompt = SCHEMA_LINKING_PROMPT.format(
            question=question,
            evidence=evidence,
            retrieved_values=retrieved_str,
            full_schema=full_schema_str,
        )

        response = self.llm.generate(prompt, temperature=0.0)

        try:
            linked = json.loads(response)
            # Validate against actual DB schema
            schema = get_schema(db_path)

            for table in linked["relevant_tables"]:
                if table not in schema:
                    raise ValueError(f"Table not found: {table}")

            for table, cols in linked["relevant_columns"].items():
                if table not in schema:
                    raise ValueError(f"Table not found in columns: {table}")
                for col in cols:
                    if col not in schema[table]:
                        raise ValueError(f"Column not found: {table}.{col}")

            # Build linked schema string
            linked_schema_str = build_linked_schema_string(
                linked, db_path, tables_json_path
            )
            linked["linked_schema_str"] = linked_schema_str

            log_stage(logger, "schema_linking", {
                "num_tables": len(linked["relevant_tables"]),
                "num_columns": sum(len(v) for v in linked["relevant_columns"].values()),
                "status": "success",
            })
            return linked

        except Exception as e:
            logger.warning(f"Schema linking failed ({e}), falling back to full schema")
            schema = get_schema(db_path)
            fallback = {
                "relevant_tables": list(schema.keys()),
                "relevant_columns": {t: cols for t, cols in schema.items()},
                "linked_schema_str": full_schema_str,
            }
            log_stage(logger, "schema_linking", {
                "num_tables": len(fallback["relevant_tables"]),
                "status": "fallback",
                "error": str(e),
            })
            return fallback
