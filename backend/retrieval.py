"""Hybrid retrieval combining dense cosine similarity and SQLite FTS5 BM25 via RRF."""

from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache
import hashlib
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from google import genai

try:
    from backend.config import (
        DB_PATH,
        EMBEDDING_DIM,
        RRF_K,
        TOPIC_CONTINUITY_BOOST,
    )
    from backend.ingest import (
        embed_text,
        get_connection,
        get_genai_client,
    )
except ImportError:
    from config import (
        DB_PATH,
        EMBEDDING_DIM,
        RRF_K,
        TOPIC_CONTINUITY_BOOST,
    )
    from ingest import (
        embed_text,
        get_connection,
        get_genai_client,
    )


def _sanitize_fts_query(query: str) -> str:
    """Normalize comma-formatted numbers and join terms with OR for safe FTS5 MATCH queries."""
    normalized = re.sub(r"(?<=\d),(?=\d)", "", query.lower())
    tokens = list(dict.fromkeys(re.findall(r"[a-z0-9]+", normalized)))
    return " OR ".join(tokens)


class _PolicyReader:
    """Bounded, process-local cache. Never store session data or employee answers."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.identity = None
        self.conn = None
        self.checked_at = 0
        self.version = None
        self.hashes = None
        self.rows = ()
        self.matrix = None
        self.keywords = OrderedDict()

    def _connect(self):
        stat = self.path.stat()
        identity = (stat.st_dev, stat.st_ino)
        if identity != self.identity:
            if self.conn is not None:
                self.conn.close()
            self.conn = get_connection(self.path)
            self.conn.execute("PRAGMA query_only=ON")
            self.identity = identity
            self.version = self.hashes = None
            self.keywords.clear()
        return self.conn

    def _refresh(self, conn, version):
        # Ledger writes also change data_version. Reload content and vectors
        # only if at least one section digest or ID changed.
        hashes = dict(conn.execute("SELECT section_id, sha256_hash FROM chunks ORDER BY id"))
        if hashes != self.hashes:
            records = tuple(conn.execute(
                "SELECT section_id, topic, content, embedding FROM chunks ORDER BY id"
            ))
            matrix = None
            if records:
                matrix = np.vstack([np.frombuffer(r["embedding"], np.float32) for r in records])
                matrix.flags.writeable = False
            self.rows, self.matrix, self.hashes = records, matrix, hashes
            self.keywords.clear()
        self.version = version

    def read(self, fts_query: str, started: float, policy_hashes: dict[str, str] | None):
        digest = hashlib.sha256(fts_query.encode()).digest()
        with self.lock:
            # Use the hashes already read by the engine, or a WAL check made
            # after this lookup started. Neither path uses a time-based TTL.
            if digest in self.keywords and (
                started <= self.checked_at or (policy_hashes is not None and policy_hashes == self.hashes)
            ):
                self.keywords.move_to_end(digest)
                return self.rows, self.matrix, self.keywords[digest]
            checked_at = time.perf_counter()
            try:
                conn = self._connect()
            except FileNotFoundError:
                return (), None, {}
            if digest in self.keywords:
                if conn.execute("PRAGMA data_version").fetchone()[0] == self.version:
                    self.checked_at = checked_at
                    self.keywords.move_to_end(digest)
                    return self.rows, self.matrix, self.keywords[digest]

            # Read all ranking inputs from the same snapshot on a miss.
            with conn:
                conn.execute("BEGIN")
                version = conn.execute("PRAGMA data_version").fetchone()[0]
                if version != self.version:
                    if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='chunks'").fetchone():
                        return (), None, {}
                    self._refresh(conn, version)
                if digest not in self.keywords:
                    self.keywords[digest] = _bm25_ranks(conn, fts_query) if self.rows else {}
                    if len(self.keywords) > 256:
                        self.keywords.popitem(last=False)
                self.checked_at = checked_at
                return self.rows, self.matrix, self.keywords[digest]


@lru_cache(maxsize=8)
def _reader(path: Path) -> _PolicyReader:
    return _PolicyReader(path)


def close_policy_reader(path: Path) -> None:
    """Release a disposable benchmark DB before Windows removes its directory."""
    reader = _reader(path.absolute())
    with reader.lock:
        if reader.conn is not None:
            reader.conn.close()
        reader.conn = reader.identity = reader.version = reader.hashes = None
        reader.rows, reader.matrix = (), None
        reader.keywords.clear()


def _dense_ranks(
    query_vec: np.ndarray, rows: tuple[sqlite3.Row, ...], matrix: np.ndarray
) -> dict[str, tuple[int, float]]:
    """Compute exact cosine similarity on the immutable normalized policy matrix."""
    if matrix.shape[1] != EMBEDDING_DIM or query_vec.shape[0] != EMBEDDING_DIM:
        raise ValueError(
            f"Expected {EMBEDDING_DIM}-dim vectors, got matrix={matrix.shape[1]}, query={query_vec.shape[0]}."
        )
    scores = matrix @ query_vec
    order = np.argsort(-scores)
    return {
        rows[int(idx)]["section_id"]: (rank, float(scores[int(idx)]))
        for rank, idx in enumerate(order, start=1)
    }


def _bm25_ranks(
    conn: sqlite3.Connection, fts_query: str
) -> dict[str, tuple[int, float]]:
    """Query SQLite FTS5 using BM25 (more negative score = stronger keyword match)."""
    if not fts_query:
        return {}
    cursor = conn.execute(
        """
        SELECT section_id, bm25(chunks_fts) AS bm25_score
        FROM chunks_fts
        WHERE chunks_fts MATCH ?
        ORDER BY bm25_score ASC
        """,
        (fts_query,),
    )
    return {
        row["section_id"]: (rank, float(row["bm25_score"]))
        for rank, row in enumerate(cursor.fetchall(), start=1)
    }


def hybrid_search(
    query: str,
    active_topic: str | None = None,
    top_k: int = 3,
    rrf_k: int = RRF_K,
    topic_boost: float = TOPIC_CONTINUITY_BOOST,
    db_path: Path = DB_PATH,
    client: genai.Client | None = None,
    query_vec: np.ndarray | None = None,
    baseline_k: int = 0,
    adaptive: bool = False,
    policy_hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Fuse dense and FTS5 ranks. Only pass policy_hashes from this turn's DB read."""
    start = time.perf_counter()

    def empty():
        return {"query": query, "active_topic": active_topic, "results": [],
                "elapsed_ms": round((time.perf_counter() - start) * 1000, 3)}

    if not query or not query.strip() or top_k <= 0:
        return empty()
    reader = _reader(db_path.absolute())
    rows, matrix, bm25 = reader.read(_sanitize_fts_query(query), start, policy_hashes)
    if not rows:
        return empty()
    # Never hold a reader transaction or lock while waiting on Gemini.
    if query_vec is None:
        query_vec = embed_text(client or get_genai_client(), query.strip())
    dense = _dense_ranks(query_vec, rows, matrix)

    normalized_active = active_topic.strip().lower() if active_topic else None
    scored_results: list[dict[str, Any]] = []

    for row in rows:
        section_id = row["section_id"]
        topic = row["topic"]
        dense_rank, dense_score = dense[section_id]
        bm25_entry = bm25.get(section_id)
        bm25_rank = bm25_entry[0] if bm25_entry else None
        bm25_score = bm25_entry[1] if bm25_entry else None

        rrf_score = 1.0 / (rrf_k + dense_rank)
        if bm25_rank is not None:
            rrf_score += 1.0 / (rrf_k + bm25_rank)

        applied_boost = (
            topic_boost
            if normalized_active and topic.strip().lower() == normalized_active
            else 0.0
        )
        final_score = rrf_score + applied_boost

        scored_results.append(
            {
                "section_id": section_id,
                "topic": topic,
                "content": row["content"],
                "score": round(final_score, 6),
                "rrf_score": round(rrf_score, 6),
                "dense_score": round(dense_score, 6),
                "dense_rank": dense_rank,
                "bm25_score": round(bm25_score, 6) if bm25_score is not None else None,
                "bm25_rank": bm25_rank,
                "continuity_boost": applied_boost,
            }
        )

    # Unboosted top-k for the baseline comparison uses the same ranks.
    baseline = sorted(scored_results, key=lambda item: (
        -item["rrf_score"], -item["dense_score"], item["section_id"]
    ))[:baseline_k] if baseline_k else []
    scored_results.sort(
        key=lambda item: (-item["score"], -item["dense_score"], item["section_id"])
    )

    selected = select_clauses(query, scored_results, active_topic) if adaptive else scored_results[:top_k]
    return {
        "query": query,
        "active_topic": active_topic,
        "elapsed_ms": round((time.perf_counter() - start) * 1000, 3),
        "results": selected,
        **({"baseline_results": baseline} if baseline_k else {}),
    }


def select_clauses(query, results, topic):
    """Retain conditions in the same sentence. Expand for ties and compound requests."""
    if not results:
        return []
    words = set(re.findall(r"[a-z]{3,}", query.lower())) - {
        "the", "and", "can", "for", "what", "how", "are", "does", "limit", "cap", "policy", "claim", "reimbursement", "eligible", "monthly",
    }
    groups = ("broadband internet wifi", "desk chair ergonomic monitor", "commute pass transit",
              "fitness gym wellness", "learning course exam certification", "approval approves manager finance")
    for group in groups:
        if words.intersection(group.split()):
            words.update(group.split())
    candidates = []
    for row in results:
        body = row["content"].split("\n", 1)
        content = body[-1] if body[0].startswith(("#", "[Policy Section:")) else row["content"]
        for clause in re.split(r"(?<=\.)\s+|\n+", content.strip()):
            if clause:
                hits = len(words.intersection(re.findall(r"[a-z]+", clause.lower())))
                candidates.append((hits, {**row, "content": clause}))
    if not candidates:
        return []
    candidates.sort(key=lambda pair: pair[0], reverse=True)
    # A second clause must add evidence, or be needed to disambiguate a weak match.
    strong = candidates[0][1]["topic"] == topic and candidates[0][0] > 0
    expand = not strong or (len(candidates) > 1 and candidates[1][0] > 0)
    return [row for _, row in candidates[:2 if expand else 1]]


if __name__ == "__main__":
    import json
    import sys

    sample_query = " ".join(sys.argv[1:]) or "Bengaluru hotel reimbursement cap"
    print(json.dumps(hybrid_search(sample_query), indent=2, ensure_ascii=False))
