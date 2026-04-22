#!/usr/bin/env python3
"""Preprocess all databases to build LSH indexes for value retrieval."""

import argparse
import os
import pickle
import sqlite3
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import yaml
from datasketch import MinHash, MinHashLSH
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.logger import get_logger

logger = get_logger(__name__)


import re

# Paper Section 2.1: LSH matches entity values (names, categories, locations)
# from question keywords. Skip columns that are clearly IDs/hashes/UUIDs.
_ID_COL_PATTERN = re.compile(
    r"(^id$|_id$|Id$|uuid|guid|hash|token|key$|code$|url|path|foil.*id|kingdom.*id)",
    re.IGNORECASE,
)

def _is_entity_column(col_name: str, col_type: str) -> bool:
    """Return True if column likely holds entity values worth indexing.

    Paper uses LSH for fuzzy matching question keywords to DB values like
    names, categories, locations — not numeric IDs or hashes.
    """
    if _ID_COL_PATTERN.search(col_name):
        return False
    # Skip declared INTEGER/REAL columns
    if col_type and col_type.upper().split("(")[0].strip() in (
        "INTEGER", "INT", "REAL", "FLOAT", "DOUBLE", "NUMERIC",
        "BOOLEAN", "BLOB",
    ):
        return False
    return True


def build_lsh_index(
    db_path: str, threshold: float = 0.3, num_perm: int = 128
) -> MinHashLSH:
    """Build LSH index for a single database.

    Per paper Section 2.1: indexes entity string values (names, categories, etc.)
    for fuzzy matching against question keywords. Skips ID/hash columns and caps
    distinct values per column to keep build time and index size reasonable.
    """
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = [row[0] for row in cursor.fetchall()]

    for table in tables:
        cursor.execute(f'PRAGMA table_info("{table}")')
        columns = cursor.fetchall()
        # columns: (cid, name, type, notnull, dflt_value, pk)
        entity_cols = [
            (row[1], row[2]) for row in columns
            if not row[5]  # skip primary key columns
            and _is_entity_column(row[1], row[2])
        ]
        for col, col_type in entity_cols:
            try:
                rows = cursor.execute(
                    f'SELECT DISTINCT "{col}" FROM "{table}" '
                    f'WHERE "{col}" IS NOT NULL'
                ).fetchall()
            except Exception:
                continue
            for (val,) in rows:
                if isinstance(val, str) and len(val) > 1:
                    m = MinHash(num_perm=num_perm)
                    for token in val.lower().split():
                        m.update(token.encode("utf8"))
                    key = f"{table}.{col}:::{val}"
                    try:
                        lsh.insert(key, m)
                    except ValueError:
                        pass  # Duplicate key

    conn.close()
    return lsh


def _build_and_save(db_id, db_path, output_path, threshold, num_perm):
    """Build and save LSH index for one database. Used by ProcessPoolExecutor."""
    lsh = build_lsh_index(db_path, threshold=threshold, num_perm=num_perm)
    with open(output_path, "wb") as f:
        pickle.dump(lsh, f)
    return db_id


def main():
    parser = argparse.ArgumentParser(
        description="Build LSH indexes for all databases"
    )
    parser.add_argument(
        "--config", default="configs/config.yaml", help="Path to config file"
    )
    parser.add_argument(
        "--split",
        choices=["train", "dev", "all"],
        default="all",
    )
    parser.add_argument(
        "--workers", type=int, default=1,
        help="Parallel workers for building indexes (use CPU core count)",
    )
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    output_dir = config["preprocessed_dir"]
    os.makedirs(output_dir, exist_ok=True)

    splits = {}
    if args.split in ("train", "all"):
        splits["train"] = config["train_db_root"]
    if args.split in ("dev", "all"):
        splits["dev"] = config["dev_db_root"]

    threshold = config.get("lsh_threshold", 0.3)
    num_perm = config.get("lsh_num_perm", 128)

    for split_name, db_root in splits.items():
        if not os.path.exists(db_root):
            logger.warning(f"DB root not found: {db_root}, skipping {split_name}")
            continue

        db_dirs = sorted(
            d
            for d in os.listdir(db_root)
            if os.path.isdir(os.path.join(db_root, d))
        )
        logger.info(f"Processing {split_name}: {len(db_dirs)} databases")

        # Collect work items (skip already-built indexes)
        work = []
        for db_id in db_dirs:
            output_path = os.path.join(output_dir, f"{db_id}.pkl")
            if os.path.exists(output_path):
                continue
            db_path = os.path.join(db_root, db_id, f"{db_id}.sqlite")
            if not os.path.exists(db_path):
                logger.warning(f"Database not found: {db_path}")
                continue
            work.append((db_id, db_path, output_path))

        if not work:
            logger.info(f"All {split_name} indexes already built, skipping")
            continue

        logger.info(f"{len(work)} databases to index with {args.workers} workers")

        if args.workers <= 1:
            for db_id, db_path, output_path in tqdm(work, desc=f"LSH [{split_name}]"):
                lsh = build_lsh_index(db_path, threshold=threshold, num_perm=num_perm)
                with open(output_path, "wb") as f:
                    pickle.dump(lsh, f)
                logger.info(f"Built LSH index for {db_id}")
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as executor:
                futures = {
                    executor.submit(
                        _build_and_save, db_id, db_path, output_path,
                        threshold, num_perm
                    ): db_id
                    for db_id, db_path, output_path in work
                }
                for future in tqdm(
                    as_completed(futures), total=len(futures),
                    desc=f"LSH [{split_name}]"
                ):
                    db_id = futures[future]
                    try:
                        future.result()
                        logger.info(f"Built LSH index for {db_id}")
                    except Exception as e:
                        logger.warning(f"Failed to build LSH for {db_id}: {e}")

    logger.info("LSH preprocessing complete")


if __name__ == "__main__":
    main()
