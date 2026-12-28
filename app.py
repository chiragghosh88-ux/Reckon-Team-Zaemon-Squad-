"""Vercel FastAPI entrypoint. Local uvicorn continues to use backend.main."""
import os
from pathlib import Path
import tempfile

if os.getenv("VERCEL"):
    # Each worker has its own writable copy, never mutate the deployed source.
    work = Path(tempfile.mkdtemp(prefix="reckon-"))
    policy = work / "policies.md"
    policy.write_bytes((Path(__file__).parent / "data/policies.md").read_bytes())
    os.environ["RECKON_POLICIES_PATH"] = str(policy)
    os.environ["RECKON_DB_PATH"] = str(work / "reckon.db")

from backend import main

app = main.app

if os.getenv("VERCEL"):
    from backend.preview import PreviewStore
    store = PreviewStore.from_env()
    app.state.temporary_storage = store is None
    if store:
        app.state.shared_storage = True
        app.middleware("http")(store.dispatch)

    @app.get("/healthz")
    def health():
        return {"status": "ok", "storage": "shared" if store else "temporary",
                "gemini": bool(main.config.GEMINI_API_KEY),
                "admin": bool(main.config.ADMIN_API_KEY)}
