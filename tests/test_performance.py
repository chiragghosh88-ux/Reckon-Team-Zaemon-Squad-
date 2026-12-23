"""Verify authorization, credential handling and the two report sources."""
import json
from types import SimpleNamespace
from unittest.mock import patch
import secrets
import unittest

from fastapi.testclient import TestClient
from backend import config, main


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        token = secrets.token_hex(32)
        self.enterContext(patch.object(config, "ADMIN_API_KEY", token))
        self.headers = {"X-Admin-API-Key": token}
        self.client = TestClient(main.app)
        self.url = "/api/benchmarks/live"

    def test_no_unapproved_or_mock_run(self):
        with patch.object(config, "GEMINI_API_KEY", ""), patch.object(main.subprocess, "run") as run:
            self.assertEqual(self.client.post(self.url).status_code, 401)
            self.assertEqual(self.client.post(self.url, headers={"X-Admin-API-Key":"bad"}).status_code, 401)
            self.assertEqual(self.client.post(self.url, headers=self.headers).status_code, 503)
            run.assert_not_called()

    def test_fixed_command_and_overlap_protection(self):
        with patch.object(config, "GEMINI_API_KEY", secrets.token_hex()), patch.object(main.subprocess, "run") as run:
            with main._benchmark_lock:
                self.assertEqual(self.client.post(self.url, headers=self.headers).status_code, 409)
                run.assert_not_called()
            run.return_value = SimpleNamespace(stdout='{"source":"local WAL"}')
            self.assertEqual(self.client.post(self.url, headers=self.headers).status_code, 502)
            run.return_value = SimpleNamespace(stdout='{"source":"live Gemini","accuracy":{"attempted":10},"loads":[{"concurrency":100}]}')
            result = self.client.post(self.url, headers=self.headers)
            self.assertEqual(result.status_code, 200)
            self.assertEqual(run.call_args.args[0][1:], ["-m","tests.performance","--live"])
            self.assertIn("no-store",result.headers["cache-control"])

    def test_local_report_has_no_synthetic_gemini_values(self):
        report = json.loads((config.STATIC_DIR / "local-benchmark.json").read_text())
        self.assertIsNone(report["accuracy"])
        self.assertEqual(report["source"], "local WAL")
        for load in report["loads"]:
            self.assertEqual(load["concurrency"], 100)
            self.assertEqual(load["completed"] + load["errors"], 100)
            self.assertEqual(load["http_ms"]["count"], load["completed"])
