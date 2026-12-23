"""Run this checkout on a free loopback port, then verify the build before opening."""
import argparse
from contextlib import ExitStack
from functools import partial
import os
from pathlib import Path
import secrets
import shutil
import socket
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from urllib.request import build_opener, ProxyHandler
import webbrowser

ROOT = Path(__file__).resolve().parent


def demo_app(stack):
    # Set paths before importing the app. Never write to a real employee DB or policy.
    directory = Path(stack.enter_context(tempfile.TemporaryDirectory()))
    policy = directory / "policies.md"
    shutil.copyfile(ROOT / "data/policies.md", policy)
    key = secrets.token_hex(6)
    os.environ.update(RECKON_DB_PATH=str(directory / "demo.db"), RECKON_POLICIES_PATH=str(policy),
                      GEMINI_API_KEY="", GEMINI_API_KEY_SECONDARY="", ADMIN_API_KEY=key)
    from backend import main, retrieval
    from tests.test_eval_suite import PolicyAwareMockModels
    client = SimpleNamespace(models=PolicyAwareMockModels())
    main.app.state.demo = True
    for name in ("ingest_policies", "answer_query", "run_dual_chat"):
        setattr(main, name, partial(getattr(main, name), client=client))
    stack.callback(retrieval.close_policy_reader, main.DB_PATH)
    print("DEMO ONLY - Gemini responses and embeddings are simulated. Temporary data.")
    print("Temporary demo admin key (PDF upload):", key, flush=True)
    return main


def open_checked(server, url):
    opener = build_opener(ProxyHandler({}))
    for _ in range(1200):
        if server.started:
            try:
                with opener.open(url, timeout=10) as response:
                    html = response.read().decode()
                for marker in ('id="theme-toggle"', 'id="show-performance"', 'id="btn-pricing"', 'application/pdf'):
                    if marker not in html:
                        raise RuntimeError("Dashboard file is from an older version.")
                print("Verified updated RECKON dashboard:", url, flush=True)
                webbrowser.open_new_tab(url)
            except Exception as exc:
                print("Could not verify or open the page:", exc, flush=True)
            return
        time.sleep(.1)


def main():
    import uvicorn
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true")
    mode.add_argument("--live", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    with ExitStack() as stack:
        if args.demo:
            backend = demo_app(stack)
        else:
            from backend import main as backend
            if not backend.config.GEMINI_API_KEY:
                sys.exit("Add GEMINI_API_KEY to .env beside launch.py or use START-DEMO.cmd.")
            if not backend.config.ADMIN_API_KEY:
                print("Admin features disabled until ADMIN_API_KEY is set in .env.")
        sock = stack.enter_context(socket.socket())
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}/"
        print("Keep this window open. Press Ctrl+C to stop. Server:", url, flush=True)
        server = uvicorn.Server(uvicorn.Config(backend.app, access_log=False))
        threading.Thread(target=open_checked, args=(server, url), daemon=True).start()
        server.run(sockets=[sock])


if __name__ == "__main__":
    main()
