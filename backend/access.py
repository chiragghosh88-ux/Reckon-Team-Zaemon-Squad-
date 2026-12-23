"""Bind an employee session to its first client. Keep admin credentials server-side."""
from __future__ import annotations

import contextlib
import hashlib
import re
import secrets
from pathlib import Path

from fastapi import HTTPException, Request, Response

if __package__:
    from . import config
    from .engine import ensure_engine_tables, session_namespaces
    from .ingest import get_connection
else:
    import config
    from engine import ensure_engine_tables, session_namespaces
    from ingest import get_connection


def require_admin(request: Request) -> None:
    keys = request.headers.getlist("X-Admin-API-Key")
    expected = config.ADMIN_API_KEY
    if (not expected or not expected.strip() or len(keys) != 1
            or not secrets.compare_digest(keys[0].encode(), expected.encode())):
        raise HTTPException(status_code=401, detail="Admin authorization required.")


def session_id_for(request: Request, session_id: str | None) -> str | None:
    headers = request.headers.getlist("X-Session-ID")
    if len(headers) > 1 or (headers and session_id is not None and headers[0] != session_id):
        raise HTTPException(status_code=400, detail="Conflicting session IDs.")
    sid = headers[0] if headers else session_id
    # The engine reserves both suffixes for its private dual-mode transcripts.
    if sid is not None and (
        not re.fullmatch(r"[A-Za-z0-9_-]{1,96}", sid)
        or sid.endswith(("__baseline", "__optimized"))
    ):
        raise HTTPException(status_code=400, detail="Invalid session ID.")
    return sid


def require_employee(request: Request, response: Response, sid: str | None, db_path: Path) -> str:
    """Check ownership before any access to conversation data, even on a reset."""
    if sid is None:
        raise HTTPException(status_code=400, detail="A session ID is required.")
    # The frontend always sends its own tab-only token. Cookie-aware HTTP clients
    # can instead keep the automatically issued credential between API requests.
    tokens = request.headers.getlist("X-Session-Token")
    token = tokens[0] if tokens else request.cookies.get("reckon_client")
    if token is None:
        token = secrets.token_hex(32)
        response.set_cookie("reckon_client", token, httponly=True, samesite="strict",
                            secure=request.url.scheme == "https", path="/api")
    if len(tokens) > 1 or not re.fullmatch(r"[0-9a-f]{64}", token):
        raise HTTPException(status_code=401, detail="Invalid session credential.")

    digest = hashlib.sha256(token.encode()).digest()
    ensure_engine_tables(db_path)
    with contextlib.closing(get_connection(db_path)) as conn, conn:
        lookup = "SELECT owner_digest FROM employee_sessions WHERE session_id=?"
        row = conn.execute(lookup, (sid,)).fetchone()
        if row is None:
            # Recheck under the write lock before allowing a first-use claim.
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(lookup, (sid,)).fetchone()
        if row is not None:
            if not secrets.compare_digest(row[0], digest):
                raise HTTPException(status_code=401, detail="Invalid session credential.")
        else:
            # Never transfer pre-upgrade data (including the old shared demo)
            # to the first visitor who supplies a previously used ID.
            for table in ("session_state", "chat_history", "cost_ledger", "semantic_cache"):
                if conn.execute(
                    f"SELECT 1 FROM {table} WHERE session_id IN (?, ?, ?) LIMIT 1",
                    session_namespaces(sid),
                ).fetchone():
                    raise HTTPException(status_code=401, detail="Start a new session.")
            conn.execute("INSERT INTO employee_sessions(session_id, owner_digest) VALUES (?, ?)", (sid, digest))
    return sid
