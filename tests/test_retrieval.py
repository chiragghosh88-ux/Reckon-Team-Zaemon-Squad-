"""Offline correctness and instrumentation checks. No timings from these tests are benchmarks."""
import asyncio
from contextlib import closing
from functools import partial
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from backend import config, engine, ingest, main, retrieval
from tests import load_test, test_eval_suite

QUESTION = "What is our monthly broadband reimbursement limit?"


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        workdir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.db = workdir / "test.db"
        self.policy = workdir / "policies.md"
        self.text = config.POLICIES_PATH.read_text(encoding="utf-8")
        self.policy.write_text(self.text, encoding="utf-8")
        self.client = SimpleNamespace(models=test_eval_suite.PolicyAwareMockModels())
        self.ingest = partial(ingest.ingest_policies, self.policy, self.db, client=self.client)
        self.ingest()
        self.vec = ingest.embed_text(self.client, QUESTION)
        self.search = partial(retrieval.hybrid_search, QUESTION, db_path=self.db, query_vec=self.vec)
        self.ask = partial(engine.answer_query, query=QUESTION, session_id="employee", db_path=self.db,
                           client=self.client)
        self.addCleanup(retrieval._reader.cache_clear)

    def test_wal_reuses_matrix_and_fts_until_digests_change(self):
        with patch.object(retrieval.np, "vstack", wraps=retrieval.np.vstack) as stack, \
             patch.object(retrieval, "_bm25_ranks", wraps=retrieval._bm25_ranks) as ranks:
            first = self.search()["results"]
            self.assertIn("1,200/month", first[0]["content"])
            with closing(ingest.get_connection(self.db)) as conn, conn:
                self.assertEqual(conn.execute("PRAGMA journal_mode").fetchone()[0], "wal")
                conn.execute("CREATE TABLE unrelated(value INTEGER)")
            self.assertEqual(self.search()["results"], first)
            self.assertEqual((stack.call_count, ranks.call_count), (1, 1))
            self.policy.write_text(self.text.replace("1,200/month", "1,800/month"), encoding="utf-8")
            self.assertEqual(self.ingest()["embedded"], 1)
            self.assertIn("1,800/month", self.search()["results"][0]["content"])
            self.assertEqual((stack.call_count, ranks.call_count), (2, 2))
            self.policy.write_text(self.text.split("## Remote")[0], encoding="utf-8")
            self.assertEqual(self.ingest()["deleted"], 5)
            self.assertEqual(len(self.search()["results"]), 1)

    def test_rrf_unboosted_ranking_reused_for_baseline(self):
        baseline = self.search(top_k=5)["results"]
        paired = self.search(active_topic="Approvals & Payout", topic_boost=1, top_k=2, baseline_k=5)
        self.assertEqual(paired["results"][0]["topic"], "Approvals & Payout")
        self.assertEqual([x["section_id"] for x in paired["baseline_results"]],
                         [x["section_id"] for x in baseline])

    def test_one_search_per_miss_and_zero_provider_calls_on_exact_repeat(self):
        with patch.object(engine, "hybrid_search", wraps=retrieval.hybrid_search) as search:
            first = self.ask()
            self.assertIsNotNone(first["retrieval_ms"])
            self.assertEqual(first["provider_events"], {"embedding_attempts": 1, "generation_attempts": 1})
            with patch.object(self.client.models, "embed_content", side_effect=AssertionError), \
                 patch.object(self.client.models, "generate_content", side_effect=AssertionError):
                hit = self.ask()
            self.assertEqual(hit["answer"], first["answer"])
            self.assertTrue(hit["cache_hit"])
            self.assertIsNone(hit["retrieval_ms"])
            self.assertEqual(hit["tokens"]["embed"], 0)
            self.assertEqual(hit["costs"]["stage_04_retrieval"], 0)
            self.assertEqual(search.call_count, 1)
            self.policy.write_text(self.text.replace("1,200/month", "1,800/month"), encoding="utf-8")
            self.ingest()
            updated = self.ask()
            self.assertFalse(updated["cache_hit"])
            self.assertEqual(search.call_count, 2)
            self.assertIn("1,800/month", updated["sources"][0]["content"])

    def test_paraphrase_still_uses_semantic_match(self):
        self.ask()
        other = self.ask(query="What is our monthly broadband reimbursement limit please?")
        self.assertTrue(other["cache_hit"])
        self.assertGreater(other["tokens"]["embed"], 0)
        self.assertIsNone(other["retrieval_ms"])
        self.assertEqual(other["costs"]["stage_04_retrieval"], 0)
        self.assertGreater(other["costs"]["stage_02_embeddings"], 0)
        self.assertEqual(other["provider_events"], {"embedding_attempts": 1})

    def test_dual_embeds_once_but_generates_for_both_modes(self):
        models = self.client.models
        with patch.object(models, "embed_content", wraps=models.embed_content) as embed, \
             patch.object(models, "generate_content", wraps=models.generate_content) as generate:
            result = asyncio.run(engine.run_dual_chat("paired", QUESTION, self.db, self.client))
        self.assertEqual((embed.call_count, generate.call_count), (1, 2))
        self.assertNotEqual(result["baseline"]["session_id"], result["optimized"]["session_id"])

    def test_unchanged_files_skip_ingestion_and_equal_length_edit_syncs(self):
        with patch.object(main, "POLICIES_PATH", self.policy), patch.object(main, "DB_PATH", self.db), \
             patch.object(main, "ingest_policies", wraps=partial(ingest.ingest_policies, client=self.client)) as sync:
            main._ensure_kb_ready()
            main._ensure_kb_ready()
            self.assertEqual(sync.call_count, 1)
            self.policy.write_text(self.text.replace("1,200/month", "1,800/month"), encoding="utf-8")
            main._ensure_kb_ready()
            self.assertEqual(sync.call_count, 2)
            self.assertIn("1,800/month", self.search()["results"][0]["content"])

    def test_no_live_fallback_when_key_missing(self):
        with patch.object(test_eval_suite, "GEMINI_API_KEY", ""), \
             patch.object(test_eval_suite, "PolicyAwareMockModels", side_effect=AssertionError):
            with self.assertRaisesRegex(RuntimeError, "GEMINI_API_KEY"):
                test_eval_suite.run_benchmark(live=True)

    def test_latency_percentiles_and_error_denominators(self):
        self.assertEqual(load_test.percentiles(range(1, 101)),
                         {"count": 100, "p50": 50, "p95": 95, "p99": 99})
        rows = [("503", 10, {"provider_events": {"503": 2}}), ("ReadTimeout", None, {})]
        report = load_test.summarize(rows, 20, "rag", "baseline")
        self.assertEqual(report["error_pct"], 100)
        self.assertIsNone(report["http_ms"]["p95"])
        self.assertEqual(report["provider_events"]["503"], 2)
        self.assertNotIn("avg_rate_card_inr", report)
