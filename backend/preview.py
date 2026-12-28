"""Small Vercel previews only. Save one consistent policy + SQLite backup in private Redis."""
import asyncio
import base64
import json
import os
import sqlite3
import tempfile
import zlib
from contextlib import closing
from pathlib import Path

import httpx
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from backend import main, retrieval

# Reject a concurrent write instead of overwriting another worker's changes.
CAS = """
local current = redis.call('hget', KEYS[1], 'rev') or '0'
if current ~= ARGV[1] then return 0 end
redis.call('hset', KEYS[1], 'rev', tonumber(current)+1, 'snapshot', ARGV[2])
return 1
"""


class PreviewStore:
    def __init__(self, url, token, key):
        self.url, self.token, self.key = url, token, key
        self.lock = asyncio.Lock()
        self.seed = main.POLICIES_PATH.read_bytes()

    @classmethod
    def from_env(cls):
        url = os.getenv("UPSTASH_REDIS_REST_URL") or os.getenv("KV_REST_API_URL")
        token = os.getenv("UPSTASH_REDIS_REST_TOKEN") or os.getenv("KV_REST_API_TOKEN")
        if not url and not token:
            return None
        if not (url and url.startswith("https://") and token):
            raise RuntimeError("Configure both private Redis REST settings")
        branch = os.getenv("VERCEL_GIT_COMMIT_REF") or os.getenv("VERCEL_URL", "local")
        return cls(url, token, "reckon:v1:" + os.getenv("VERCEL_ENV", "preview") + ":" + branch)

    async def command(self, *args):
        async with httpx.AsyncClient(timeout=10) as client:
            reply = await client.post(self.url, headers={"Authorization": "Bearer " + self.token},
                                      json=list(args))
            reply.raise_for_status()
            return reply.json()["result"]

    def restore(self, snapshot):
        db = main.DB_PATH
        retrieval.close_policy_reader(db)
        main._kb_ready = None
        for suffix in ("-shm", "-wal", ""):
            Path(str(db) + suffix).unlink(missing_ok=True)
        if snapshot:
            policy, data = json.loads(zlib.decompress(base64.b64decode(snapshot)))
            main.POLICIES_PATH.write_text(policy, encoding="utf-8")
            db.write_bytes(base64.b64decode(data))
        else:
            main.POLICIES_PATH.write_bytes(self.seed)
        main.ensure_engine_tables(db)
        main.auth.bootstrap(db)

    def snapshot(self):
        with tempfile.TemporaryDirectory(dir=main.DB_PATH.parent) as folder:
            copy = Path(folder) / "snapshot.db"
            with closing(sqlite3.connect(main.DB_PATH)) as src, closing(sqlite3.connect(copy)) as dst:
                src.backup(dst)
            data = [main.POLICIES_PATH.read_text(encoding="utf-8"),
                    base64.b64encode(copy.read_bytes()).decode()]
        return base64.b64encode(zlib.compress(json.dumps(data).encode())).decode()

    async def dispatch(self, request, call_next):
        path = request.url.path
        if not path.startswith("/api/") or path == "/api/benchmarks/live":
            return await call_next(request)
        async with self.lock:
            try:
                rev, snapshot = await self.command("HMGET", self.key, "rev", "snapshot")
                await run_in_threadpool(self.restore, snapshot)
                response = await call_next(request)
                read_only = request.method == "GET" and path.startswith(("/api/hr/", "/api/auth/"))
                if not read_only and response.status_code < 400 and path != "/api/policies/pdf-preview":
                    data = await run_in_threadpool(self.snapshot)
                    if not await self.command("EVAL", CAS, 1, self.key, rev or "0", data):
                        return JSONResponse({"detail": "Concurrent update. Please retry."}, 409)
                return response
            except (httpx.HTTPError, KeyError, ValueError, zlib.error, sqlite3.Error):
                return JSONResponse({"detail": "Preview storage unavailable. Please retry."}, 503)
