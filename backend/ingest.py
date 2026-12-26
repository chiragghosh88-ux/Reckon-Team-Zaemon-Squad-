"""Ingestion pipeline for RECKON HR policies into SQLite + FTS5."""

from __future__ import annotations

import contextlib
import hashlib
if __package__:
    from . import policy_store
else:
    import policy_store
import os
import re
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

try:
    from backend.config import (
        DB_PATH,
        EMBEDDING_DIM,
        EMBEDDING_MODEL,
        GEMINI_API_KEY_SECONDARY,
        POLICIES_PATH,
        ROOT_DIR,
    )
except ImportError:
    from config import (
        DB_PATH,
        EMBEDDING_DIM,
        EMBEDDING_MODEL,
        GEMINI_API_KEY_SECONDARY,
        POLICIES_PATH,
        ROOT_DIR,
    )


def get_genai_client() -> genai.Client:
    """Load .env and return an authenticated primary Google GenAI client."""
    load_dotenv(ROOT_DIR / ".env")
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add your Google AI Studio key to .env first."
        )
    return genai.Client(api_key=api_key)


def get_secondary_genai_client() -> genai.Client | None:
    """Load .env and return an optional secondary Google GenAI client for 429 failover."""
    load_dotenv(ROOT_DIR / ".env")
    api_key = (os.getenv("GEMINI_API_KEY_SECONDARY", "").strip() or GEMINI_API_KEY_SECONDARY).strip()
    if not api_key:
        return None
    return genai.Client(api_key=api_key)


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Open a thread-safe WAL SQLite connection with busy timeout."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=5.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    """Create the chunks table and FTS5 virtual table if they do not exist."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            section_id TEXT UNIQUE NOT NULL,
            topic TEXT NOT NULL,
            content TEXT NOT NULL,
            sha256_hash TEXT NOT NULL,
            embedding BLOB NOT NULL,
            dim INTEGER NOT NULL DEFAULT 256,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            section_id UNINDEXED,
            topic,
            content,
            tokenize = 'porter unicode61'
        )
        """
    )
    conn.commit()


def l2_normalize(vector: list[float] | np.ndarray) -> np.ndarray:
    """L2-normalize a vector as float32 so dot product equals cosine similarity."""
    arr = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return arr
    return (arr / norm).astype(np.float32)


def embed_text(client: genai.Client, text: str) -> np.ndarray:
    """Embed text with gemini-embedding-001 truncated to 256 dims and L2-normalized."""
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIM),
    )
    if not response.embeddings:
        raise RuntimeError("Embedding API returned no embeddings.")
    return l2_normalize(response.embeddings[0].values)


def _slugify_topic(topic: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", topic.lower()).strip("_")
    return slug or "section"


def parse_policy_sections(markdown_text: str) -> list[dict[str, str]]:
    """Split markdown text by ## section headers into hashed chunks."""
    sections: list[dict[str, str]] = []
    seen_ids: dict[str, int] = {}
    current_topic: str | None = None
    current_lines: list[str] = []

    def flush_section() -> None:
        if current_topic is None:
            return
        body = "\n".join(current_lines).strip()
        prefix = f"[Policy Section: {current_topic}]"
        content = f"{prefix}\n{body}" if body else prefix
        base_id = _slugify_topic(current_topic)
        count = seen_ids.get(base_id, 0) + 1
        seen_ids[base_id] = count
        section_id = base_id if count == 1 else f"{base_id}_{count}"
        sha256_hash = hashlib.sha256(
            f"{current_topic}\n{content}".encode("utf-8")
        ).hexdigest()
        sections.append(
            {
                "section_id": section_id,
                "topic": current_topic,
                "content": content,
                "sha256_hash": sha256_hash,
            }
        )

    for line in markdown_text.splitlines():
        header_match = re.match(r"^##\s+(.+?)\s*$", line)
        if header_match:
            flush_section()
            current_topic = header_match.group(1).strip()
            current_lines = []
        elif current_topic is not None:
            current_lines.append(line)

    flush_section()
    return sections


def _upsert_fts_row(
    conn: sqlite3.Connection, section_id: str, topic: str, content: str
) -> None:
    conn.execute("DELETE FROM chunks_fts WHERE section_id = ?", (section_id,))
    conn.execute(
        "INSERT INTO chunks_fts (section_id, topic, content) VALUES (?, ?, ?)",
        (section_id, topic, content),
    )


def ingest_policies(
    policies_path: Path = POLICIES_PATH,
    db_path: Path = DB_PATH,
    client: genai.Client | None = None,
    publish_to: Path | None = None,
) -> dict[str, Any]:
    """Parse policies.md, skip unchanged sections via SHA-256, and embed updates."""
    if not policies_path.exists():
        raise FileNotFoundError(f"Policy file not found: {policies_path}")

    markdown_text = policies_path.read_text(encoding="utf-8")
    sections = parse_policy_sections(markdown_text)

    with contextlib.closing(get_connection(db_path)) as conn, conn:
        init_db(conn)
        conn.execute("BEGIN IMMEDIATE")

        existing_hashes = {
            row["section_id"]: row["sha256_hash"]
            for row in conn.execute("SELECT section_id, sha256_hash FROM chunks")
        }
        existing_fts_ids = {
            row["section_id"]
            for row in conn.execute("SELECT section_id FROM chunks_fts")
        }

        incoming_ids = {sec["section_id"] for sec in sections}
        stale_ids = set(existing_hashes) - incoming_ids
        for stale_id in stale_ids:
            conn.execute("DELETE FROM chunks WHERE section_id = ?", (stale_id,))
            conn.execute("DELETE FROM chunks_fts WHERE section_id = ?", (stale_id,))

        embedded = 0
        skipped = 0

        for sec in sections:
            section_id = sec["section_id"]
            if existing_hashes.get(section_id) == sec["sha256_hash"]:
                if section_id not in existing_fts_ids:
                    _upsert_fts_row(conn, section_id, sec["topic"], sec["content"])
                skipped += 1
                continue

            if client is None:
                client = get_genai_client()

            vector = embed_text(client, sec["content"])
            blob = vector.tobytes()

            conn.execute(
                """
                INSERT INTO chunks (section_id, topic, content, sha256_hash, embedding, dim)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(section_id) DO UPDATE SET
                    topic = excluded.topic,
                    content = excluded.content,
                    sha256_hash = excluded.sha256_hash,
                    embedding = excluded.embedding,
                    dim = excluded.dim,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (
                    section_id,
                    sec["topic"],
                    sec["content"],
                    sec["sha256_hash"],
                    blob,
                    EMBEDDING_DIM,
                ),
            )
            _upsert_fts_row(conn, section_id, sec["topic"], sec["content"])
            embedded += 1

        version, changed = policy_store.snapshot(conn, markdown_text)
        evicted = 0
        if publish_to:
            if changed:
                evicted = policy_store.purge(conn)
            policy_store.publish(conn, policies_path, publish_to)
        else:
            conn.commit()

    return {
        "policy_version_id": version, "stale_cache_evicted": evicted,
        "total_sections": len(sections),
        "embedded": embedded,
        "skipped": skipped,
        "deleted": len(stale_ids),
        "db_path": str(db_path),
    }


if __name__ == "__main__":
    summary = ingest_policies()
    print(f"Ingestion complete: {summary}")
