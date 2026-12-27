"""Isolated loopback profiler for real policy retrieval and calculator HTTP requests.

Uses local TF-IDF in a disposable WAL database. Never use this index for Gemini.
The extra retrieval route is registered only in this process.
"""

import argparse
from collections import Counter
import math
import os
from pathlib import Path
import re
import sys
import tempfile

import numpy as np
import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def vectorizer(documents, dim):
    def counts(text):
        return Counter(re.findall(r"[a-z0-9]+", text.lower()))

    frequencies = Counter(term for text in documents for term in counts(text))
    vocabulary = {term: (i, 1 + math.log((len(documents) + 1) / (frequency + 1)))
                  for i, (term, frequency) in enumerate(frequencies.most_common(dim))}

    def encode(text):
        vector = np.zeros(dim, dtype=np.float32)
        for term, count in counts(text).items():
            if term in vocabulary:
                i, weight = vocabulary[term]
                vector[i] = count * weight
        return vector / (np.linalg.norm(vector) or 1)
    return encode


def prepare(directory):
    from shutil import copyfile

    root = Path(__file__).resolve().parents[1]
    policies = Path(directory) / "policies.md"
    copyfile(root / "data" / "policies.md", policies)
    os.environ["RECKON_DB_PATH"] = str(Path(directory) / "local.db")
    os.environ["RECKON_POLICIES_PATH"] = str(policies)
    for key in ("GEMINI_API_KEY", "GEMINI_API_KEY_SECONDARY", "BASELINE_GEMINI_API_KEY",
                "GEMINI_API_KEY_2", "GEMINI_API_KEYS", "ADMIN_API_KEY"):
        os.environ[key] = ""  # dotenv must never enable external calls or uploads here.

    from backend import ingest, main
    from backend.config import DB_PATH, EMBEDDING_DIM
    from backend.retrieval import hybrid_search

    sections = ingest.parse_policy_sections(policies.read_text(encoding="utf-8"))
    encode = vectorizer([s["content"] for s in sections], EMBEDDING_DIM)
    conn = ingest.get_connection(DB_PATH)
    try:
        with conn:
            ingest.init_db(conn)
            journal = conn.execute("PRAGMA journal_mode").fetchone()[0]
            if journal != "wal":
                raise RuntimeError("SQLite WAL unavailable")
            for s in sections:
                conn.execute("""INSERT INTO chunks(section_id,topic,content,sha256_hash,embedding,dim)
                                VALUES (:section_id,:topic,:content,:sha256_hash,:embedding,:dim)""",
                             dict(s, embedding=encode(s["content"]).tobytes(), dim=EMBEDDING_DIM))
                ingest._upsert_fts_row(conn, s["section_id"], s["topic"], s["content"])
    finally:
        conn.close()

    @main.app.post("/profile/retrieval")
    def profile(req: main.ChatRequest):
        result = hybrid_search(req.query, query_vec=encode(req.query), db_path=DB_PATH)
        return {"retrieval_ms": result["elapsed_ms"], "hit_count": len(result["results"]),
                "index": f"local TF-IDF {EMBEDDING_DIM}d + SQLite FTS5 {journal} + RRF"}

    return main.app


def serve(directory, port):
    uvicorn.run(prepare(directory), host="127.0.0.1", port=port, access_log=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8011)
    with tempfile.TemporaryDirectory() as temp:
        serve(temp, parser.parse_args().port)
