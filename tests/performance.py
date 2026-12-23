"""Run in a fresh process. Separate the load database from all employee sessions."""
import argparse
import asyncio
import contextlib
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import socket
import tempfile
import threading
import time

import uvicorn
from tests.load_test import run_load_test


def measure(app, profiles):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(app, access_log=False, log_level="error"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 90
            while not server.started:
                if not thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError("Benchmark server did not start")
                time.sleep(.02)
            return [asyncio.run(run_load_test(url, 100, profile)) for profile in profiles]
        finally:
            server.should_exit = True
            thread.join(timeout=15)


def run(live):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        report = {"started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "source": "live Gemini" if live else "local WAL", "accuracy": None}
        if live:
            # Set paths before importing config. Never touch the app's ledger or uploads.
            original = os.getenv("RECKON_POLICIES_PATH") or Path(__file__).resolve().parents[1] / "data/policies.md"
            os.environ["RECKON_DB_PATH"] = str(root / "load.db")
            os.environ["RECKON_POLICIES_PATH"] = str(root / "policies.md")
            os.environ["ADMIN_API_KEY"] = ""
            shutil.copyfile(original, root / "policies.md")
            from backend import config, main
            if not config.GEMINI_API_KEY:
                raise SystemExit("GEMINI_API_KEY is not configured. No requests sent.")
            from tests.test_eval_suite import run_benchmark
            with contextlib.redirect_stdout(io.StringIO()):
                report["accuracy"] = run_benchmark(live=True)
            main._ensure_kb_ready()
            app, profiles = main.app, ["rag"]
        else:
            from tests.local_profile import prepare
            app, profiles = prepare(directory), ["retrieval-unique", "calculator"]
        report["policy_sha256"] = hashlib.sha256((root / "policies.md").read_bytes()).hexdigest()
        from backend import config
        from backend.retrieval import close_policy_reader
        try:
            report["loads"] = measure(app, profiles)
        finally:
            close_policy_reader(config.DB_PATH)
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--live", action="store_true", help="Billable Gemini accuracy and 100 concurrent RAG requests")
    choice.add_argument("--local", action="store_true", help="Local retrieval and calculator only")
    args = parser.parse_args()
    try:
        result = run(args.live)
    except Exception as exc:
        raise SystemExit(f"Benchmark failed during setup ({type(exc).__name__}).") from None
    print(json.dumps(result, indent=2))
