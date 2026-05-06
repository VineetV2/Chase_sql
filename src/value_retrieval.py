"""Value Retrieval — Stage 1 of CHASE-SQL pipeline."""

import json
import os
import pickle
from datasketch import MinHash
from sentence_transformers import SentenceTransformer
import editdistance
import numpy as np

from src.logger import get_logger, log_stage
from src.llm import LLM

logger = get_logger(__name__)

# Prompts
KEYWORD_EXTRACTION_PROMPT = """Extract keywords from the question that are likely to appear as exact database values
(names, categories, IDs, dates).
Return a JSON array of strings only. No explanation.

Example 1:
Question: What is the average salary in the Engineering department?
Evidence: Engineering department
Schema summary: departments(dept_id, name, location), employees(emp_id, name, dept_id, salary)
Answer: ["Engineering"]

Example 2:
Question: List all employees hired after 2020 in New York.
Evidence: hired after 2020 means hire_date > '2020-01-01'
Schema summary: employees(emp_id, name, hire_date, city)
Answer: ["New York", "2020"]

Now extract:
Question: {question}
Evidence: {evidence}
Schema summary: {schema_summary}"""


class ValueRetriever:
    def __init__(self, config: dict, llm: LLM):
        self.config = config
        self.llm = llm
        self.preprocessed_dir = config["preprocessed_dir"]
        self.top_k = config.get("lsh_top_k", 5)
        self.num_perm = config.get("lsh_num_perm", 128)
        self._embed_model = None
        self._embed_model_name = config.get(
            "lsh_rerank_embedding_model", "sentence-transformers/all-MiniLM-L6-v2"
        )
        self._embed_device = config.get("lsh_rerank_device", "cpu")

    @property
    def embed_model(self):
        if self._embed_model is None:
            self._embed_model = SentenceTransformer(
                self._embed_model_name, device=self._embed_device
            )
        return self._embed_model

    def retrieve(self, question: str, evidence: str, db_id: str, schema_summary: str) -> dict:
        """Retrieve relevant database values for the question.

        Returns: {table.col: [val1, val2, ...]}
        """
        # Step 1: Load LSH index
        lsh = self._load_lsh(db_id)
        if lsh is None:
            logger.warning(f"No LSH index for {db_id}")
            return {}

        # Step 2: Extract keywords via LLM
        keywords = self._extract_keywords(question, evidence, schema_summary)
        if not keywords:
            return {}

        # Step 3-4: Query LSH + rerank per keyword
        retrieved = {}
        for keyword in keywords:
            candidates = self._query_lsh(lsh, keyword)
            if not candidates:
                continue
            # Parse candidates: "table.col:::value"
            parsed = []
            for key in candidates:
                if ":::" in key:
                    table_col, val = key.split(":::", 1)
                    parsed.append((table_col, val))

            # Rerank
            values = [v for _, v in parsed]
            reranked = self._rerank(keyword, values, self.top_k)

            # Build output
            for table_col, val in parsed:
                if val in reranked:
                    retrieved.setdefault(table_col, [])
                    if val not in retrieved[table_col]:
                        retrieved[table_col].append(val)

        log_stage(logger, "value_retrieval", {
            "num_keywords": len(keywords),
            "num_values_retrieved": sum(len(v) for v in retrieved.values()),
        })
        return retrieved

    def _load_lsh(self, db_id: str):
        """Load pickled LSH index (datasketch requires pickle serialization)."""
        path = os.path.join(self.preprocessed_dir, f"{db_id}.pkl")
        if not os.path.exists(path):
            return None
        try:
            with open(path, "rb") as f:
                return pickle.load(f)  # datasketch MinHashLSH requires pickle
        except Exception as e:
            logger.warning(f"Failed to load LSH index for {db_id}: {e}")
            return None

    def _extract_keywords(self, question: str, evidence: str, schema_summary: str) -> list:
        prompt = KEYWORD_EXTRACTION_PROMPT.format(
            question=question, evidence=evidence, schema_summary=schema_summary
        )
        response = self.llm.generate(prompt, temperature=0.0)
        try:
            keywords = json.loads(response)
            if isinstance(keywords, list):
                return [str(k) for k in keywords]
        except Exception as e:
            logger.warning(f"Keyword extraction parse failed: {e}")
        return []

    def _query_lsh(self, lsh, keyword: str) -> list:
        m = MinHash(num_perm=self.num_perm)
        for token in keyword.lower().split():
            m.update(token.encode("utf8"))
        return lsh.query(m)  # Return all matches; reranker handles top_k filtering

    def _rerank(self, keyword: str, candidates: list, top_k: int) -> list:
        if not candidates:
            return []
        keyword = str(keyword)
        normalized = [str(val) for val in candidates]
        kw_emb = self.embed_model.encode(keyword, normalize_embeddings=True)
        scored = []
        for val in normalized:
            val_emb = self.embed_model.encode(val, normalize_embeddings=True)
            emb_sim = float(np.dot(kw_emb, val_emb))
            max_len = max(len(keyword), len(val), 1)
            ed_norm = editdistance.eval(keyword.lower(), val.lower()) / max_len
            score = 0.6 * emb_sim + 0.4 * (1.0 - ed_norm)
            scored.append((val, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [v for v, _ in scored[:top_k]]
