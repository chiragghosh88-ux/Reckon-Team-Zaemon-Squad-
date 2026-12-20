"""Deterministic test suite and 10-query Accuracy-vs-Cost KPI benchmark for RECKON."""

from __future__ import annotations

import hashlib
import pathlib
import re
import sys
import tempfile
import types
import unittest
from typing import Any

import numpy as np
from google.genai import errors as genai_errors

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.config import (  # noqa: E402
    BASELINE_INPUT_PER_1M,
    BASELINE_MODEL,
    BASELINE_OUTPUT_PER_1M,
    LITE_MODEL,
    POLICIES_PATH,
    STRONG_MODEL,
)
from backend.engine import answer_query, classify_query_complexity  # noqa: E402
from backend.ingest import ingest_policies  # noqa: E402


class PolicyAwareMockModels:
    """Deterministic local mock for GenAI embeddings + policy-grounded generation."""

    _STEM_GROUPS = (
        ("travel", "hotel", "stay", "night"),
        ("metro", "bengaluru", "bangalore", "mumbai", "delhi"),
        ("tier", "4000"),
        ("meal", "meals", "alcohol", "1200"),
        ("desk", "ergonomic", "chair", "home", "broadband", "remote", "18000", "7500"),
        ("upskill", "upskilling", "learning", "exam", "certification", "passing", "vp", "25000", "35000"),
        ("transit", "commute", "pass", "bill", "500", "3000", "fitness", "wellness", "2000"),
        ("approve", "approves", "approval", "approvals", "approved", "payout", "payroll", "sla", "manager", "finance", "1500", "20000"),
    )

    def embed_content(self, model: str, contents: str, config: Any = None) -> Any:
        dim = getattr(config, "output_dimensionality", 256)
        vec = np.zeros(dim, dtype=np.float32)
        normalized = re.sub(r"(?<=\d),(?=\d)", "", contents.lower())
        tokens = re.findall(r"[a-z0-9]+", normalized)
        for idx, group in enumerate(self._STEM_GROUPS):
            hits = sum(1 for kw in group if kw in tokens)
            if hits:
                vec[idx] += 2.0 * hits
        for tok in tokens:
            h = int.from_bytes(hashlib.sha256(tok.encode()).digest()[:4], "little")
            vec[32 + (h % (dim - 32))] += 0.5
        if np.linalg.norm(vec) == 0:
            vec[0] = 1.0
        return types.SimpleNamespace(embeddings=[types.SimpleNamespace(values=vec.tolist())])

    def generate_content(self, model: str, contents: str, config: Any = None) -> Any:
        # Extract the user query and retrieved policy context from the prompt
        q_match = re.search(r"(?:Query|Current Question):\s*(.+)$", contents, re.DOTALL)
        query = q_match.group(1).strip().lower() if q_match else contents.lower()
        pol_match = re.search(r"(?:Policies|Retrieved Policies):\n(.+?)\n(?:Query|Current Question):", contents, re.DOTALL)
        context = pol_match.group(1) if pol_match else contents
        ctx_lower = context.lower()

        answer_parts: list[str] = []
        if ("hotel" in query or "stay" in query or "night" in query) and ("6,500" in context or "7,000" in context or "4,000" in context):
            cap = "₹7,000/night" if "7,000" in context else "₹6,500/night"
            if "tier-2" in query or "tier 2" in query:
                answer_parts.append("Tier-2 cities hotel cap is ₹4,000/night.")
            else:
                answer_parts.append(f"Metro cities (Bengaluru, Mumbai, Delhi) hotel cap is {cap}.")
        if "meal" in query and "1,200" in ctx_lower:
            answer_parts.append("Daily meals cap is ₹1,200/day (alcohol strictly excluded).")
        if ("alcohol" in query or "excluded" in query) and "alcohol" in ctx_lower:
            answer_parts.append("Alcohol is strictly excluded from daily meals reimbursement.")
        if ("desk" in query or "chair" in query or "ergonomic" in query) and "18,000" in ctx_lower:
            answer_parts.append("Ergonomic home-desk setup is ₹18,000 once every 24 months; manager sign-off required above ₹7,500.")
        if "broadband" in query and "1,200" in ctx_lower:
            answer_parts.append("Broadband reimbursement is ₹1,200/month.")
        if ("cert" in query or "exam" in query or "learning" in query or "upskill" in query) and "35,000" in ctx_lower:
            answer_parts.append("Annual learning budget is ₹35,000/year with 100% certification fee refund upon passing; VP approval required above ₹25,000.")
        if ("commute" in query or "transit" in query) and "3,000" in ctx_lower:
            answer_parts.append("Commute pass is ₹3,000/month (requires single bill above ₹500).")
        if ("fitness" in query or "wellness" in query) and "2,000" in ctx_lower:
            answer_parts.append("Wellness/fitness allowance is ₹2,000/month with no carry-forward.")
        if "approve" in query or "payout" in query or "sla" in query or "12,000" in query or "25,000" in query or "1,000" in query:
            if "25,000" in query or "25000" in query:
                if "vp approval" in ctx_lower:
                    answer_parts.append("Claims above ₹20,000 require Finance approval (and learning expenses above ₹25,000 require VP approval).")
                else:
                    answer_parts.append("Claims above ₹20,000 require Finance approval.")
            elif "1,000" in query or "1000" in query:
                answer_parts.append("Claims below ₹1,500 are auto-approved.")
            elif "12,000" in query or "12000" in query:
                answer_parts.append("Claims from ₹1,500 to ₹20,000 require Manager approval.")
            if "sla" in query or "payroll" in query or "payout" in query:
                answer_parts.append("Payroll settlement SLA is 7 days.")

        if "3 nights" in query and "6,500" in context:
            answer_parts.append("3 nights in Bengaluru at ₹6,500/night = ₹19,500 + meals ₹3,600 = ₹23,100 total (above ₹20,000 -> Finance approval).")

        if not answer_parts:
            answer_parts.append(context.splitlines()[0] if context else "No matching policy found.")

        ans = " ".join(answer_parts)
        prompt_tokens = max(1, len(contents) // 4)
        completion_tokens = max(1, len(ans) // 4)
        return types.SimpleNamespace(
            text=ans,
            usage_metadata=types.SimpleNamespace(
                prompt_token_count=prompt_tokens,
                candidates_token_count=completion_tokens,
            ),
        )


GOLDEN_BENCHMARK: list[dict[str, Any]] = [
    {
        "query": "Bengaluru hotel limit?",
        "expected_topic": "Domestic Travel & Stay",
        "must_contain": ["6,500", "metro"],
    },
    {
        "query": "And meals?",
        "expected_topic": "Domestic Travel & Stay",
        "must_contain": ["1,200", "alcohol"],
    },
    {
        "query": "Who approves ₹12,000?",
        "expected_topic": "Approvals & Payout",
        "must_contain": ["manager"],
    },
    {
        "query": "Bengaluru hotel limit?",
        "expected_topic": "Domestic Travel & Stay",
        "must_contain": ["6,500"],
        "expect_cache_hit": True,
    },
    {
        "query": "What is the ergonomic home-desk setup cap and when is manager sign-off needed?",
        "expected_topic": "Remote & Home Desk",
        "must_contain": ["18,000", "7,500"],
    },
    {
        "query": "What is our monthly broadband reimbursement limit?",
        "expected_topic": "Remote & Home Desk",
        "must_contain": ["1,200"],
    },
    {
        "query": "What is the annual learning budget and when is VP approval required?",
        "expected_topic": "Upskilling & Exams",
        "must_contain": ["35,000", "25,000", "vp"],
    },
    {
        "query": "What is the commute pass limit and minimum single bill rule?",
        "expected_topic": "Local Transit & Fitness",
        "must_contain": ["3,000", "500"],
    },
    {
        "query": "Does the ₹2,000 wellness fitness allowance carry forward?",
        "expected_topic": "Local Transit & Fitness",
        "must_contain": ["2,000", "no carry-forward"],
    },
    {
        "query": "For 3 nights in Bengaluru hotel plus 3 days of meals, what is the total and who approves?",
        "expected_topic": "Domestic Travel & Stay",
        "must_contain": ["23,100", "finance"],
        "must_exclude": ["manager"],
        "expect_model": "policy_calculator",
    },
]


class ReckonEvalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = pathlib.Path(self.tmp.name) / "eval.db"
        self.client = types.SimpleNamespace(models=PolicyAwareMockModels())
        ingest_policies(POLICIES_PATH, self.db_path, client=self.client)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_five_domains_and_multiturn_chiru_flow(self) -> None:
        t1 = answer_query("Bengaluru hotel limit?", session_id="chiru", db_path=self.db_path, client=self.client)
        t2 = answer_query("And meals?", session_id="chiru", db_path=self.db_path, client=self.client)
        t3 = answer_query("Who approves ₹12,000?", session_id="chiru", db_path=self.db_path, client=self.client)

        self.assertEqual(t1["session_state"]["active_topic"], "Domestic Travel & Stay")
        self.assertEqual(t1["session_state"]["city_tier"], "Metro")
        self.assertEqual(t2["session_state"]["active_topic"], "Domestic Travel & Stay")
        self.assertEqual(t3["session_state"]["active_topic"], "Approvals & Payout")
        self.assertEqual(t3["session_state"]["amount"], 12000.0)
        self.assertIn("6,500", t1["answer"])
        self.assertIn("1,200", t2["answer"])
        self.assertIn("manager", t3["answer"].lower())

    def test_complexity_router_escalation(self) -> None:
        for simple_q in (
            "Bengaluru hotel limit?",
            "And meals?",
            "Who approves ₹12,000?",
            "Tier-2 hotel limit?",
        ):
            model, top_k, _ = classify_query_complexity(simple_q)
            self.assertEqual(model, LITE_MODEL, msg=f"Expected LITE_MODEL for: {simple_q}")
            self.assertEqual(top_k, 3)

        complex_q = "For 3 nights in Bengaluru hotel plus daily meals, what is the total and who approves?"
        model, top_k, reason = classify_query_complexity(complex_q)
        self.assertEqual(model, STRONG_MODEL, msg=f"Expected STRONG_MODEL, got {model} ({reason})")
        self.assertEqual(top_k, 4)

        # The router still classifies this as complex, but a missing fact takes precedence.
        incomplete = answer_query(complex_q, session_id="router_test", db_path=self.db_path, client=self.client)
        self.assertEqual(incomplete["session_state"]["pending_slot"], "meal_days")
        self.assertEqual(incomplete["model_used"], "clarification")
        self.assertNotIn("23,100", incomplete["answer"])
        res = answer_query("Compare the learning and broadband policies.", session_id="router_test",
                           db_path=self.db_path, client=self.client)
        self.assertEqual(res["model_used"], STRONG_MODEL)
        self.assertEqual(res["routed_model"], STRONG_MODEL)

    def test_cache_numeric_city_tier_and_negation_guard(self) -> None:
        first = answer_query("Bengaluru hotel limit?", session_id="guard", db_path=self.db_path, client=self.client)
        self.assertFalse(first["cache_hit"])

        repeat = answer_query("Bengaluru hotel limit?", session_id="guard", db_path=self.db_path, client=self.client)
        self.assertTrue(repeat["cache_hit"])
        self.assertEqual(repeat["costs"]["stage_07_llm"], 0.0)

        # Different city tier must NOT hit Metro cache
        tier2 = answer_query("Tier-2 hotel limit?", session_id="guard", db_path=self.db_path, client=self.client)
        self.assertFalse(tier2["cache_hit"])
        self.assertIn("4,000", tier2["answer"])

        # Different numeric amounts must NOT hit each other's cache
        a1 = answer_query("Who approves ₹12,000?", session_id="guard", db_path=self.db_path, client=self.client)
        a2 = answer_query("Who approves ₹25,000?", session_id="guard", db_path=self.db_path, client=self.client)
        self.assertFalse(a1["cache_hit"])
        self.assertFalse(a2["cache_hit"])
        self.assertIn("finance", a2["answer"].lower())

        # Negation cue difference must NOT collide in cache
        n1 = answer_query("Are daily meals covered?", session_id="guard", db_path=self.db_path, client=self.client)
        n2 = answer_query("Are daily meals not including alcohol?", session_id="guard", db_path=self.db_path, client=self.client)
        self.assertFalse(n1["cache_hit"])
        self.assertFalse(n2["cache_hit"])

    def test_sha256_policy_update_invalidates_cache(self) -> None:
        policies_copy = pathlib.Path(self.tmp.name) / "policies.md"
        policies_copy.write_text(POLICIES_PATH.read_text(encoding="utf-8"), encoding="utf-8")
        db2 = pathlib.Path(self.tmp.name) / "sha.db"

        s1 = ingest_policies(policies_copy, db2, client=self.client)
        self.assertEqual(s1["embedded"], 5)

        r1 = answer_query("Bengaluru hotel limit?", session_id="sha", db_path=db2, client=self.client)
        self.assertIn("6,500", r1["answer"])

        # Update only Domestic Travel & Stay cap from ₹6,500 to ₹7,000
        updated_text = policies_copy.read_text(encoding="utf-8").replace("₹6,500/night", "₹7,000/night")
        policies_copy.write_text(updated_text, encoding="utf-8")
        s2 = ingest_policies(policies_copy, db2, client=self.client)
        self.assertEqual(s2["embedded"], 1)
        self.assertEqual(s2["skipped"], 4)

        r2 = answer_query("Bengaluru hotel limit?", session_id="sha", db_path=db2, client=self.client)
        self.assertFalse(r2["cache_hit"])
        self.assertIn("7,000", r2["answer"])

    def test_503_retry_and_baseline_rate_preservation(self) -> None:
        sleeps: list[float] = []

        class FlakyModels(PolicyAwareMockModels):
            def generate_content(self, model: str, contents: str, config: Any = None) -> Any:
                if model == BASELINE_MODEL:
                    raise genai_errors.ServerError(
                        503,
                        {"error": {"code": 503, "message": "UNAVAILABLE", "status": "UNAVAILABLE"}},
                    )
                return super().generate_content(model, contents, config=config)

        flaky = types.SimpleNamespace(models=FlakyModels())
        res = answer_query(
            "Bengaluru hotel limit?",
            session_id="b503",
            mode="baseline",
            db_path=self.db_path,
            client=flaky,
            sleep_fn=sleeps.append,
        )
        self.assertTrue(res["fallback_triggered"])
        self.assertEqual(res["model_used"], LITE_MODEL)
        self.assertEqual(res["routed_model"], BASELINE_MODEL)
        self.assertEqual(len(sleeps), 1)
        expected_llm = round(
            (res["tokens"]["prompt"] * BASELINE_INPUT_PER_1M + res["tokens"]["completion"] * BASELINE_OUTPUT_PER_1M)
            / 1_000_000,
            8,
        )
        self.assertEqual(res["costs"]["stage_07_llm"], expected_llm)

    def test_secondary_client_429_retry_before_lite_fallback(self) -> None:
        class Quota429Models(PolicyAwareMockModels):
            def generate_content(self, model: str, contents: str, config: Any = None) -> Any:
                if model == STRONG_MODEL:
                    raise genai_errors.ClientError(
                        429,
                        {"error": {"code": 429, "message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}},
                    )
                return super().generate_content(model, contents, config=config)

        primary_429 = types.SimpleNamespace(models=Quota429Models())
        secondary_ok = types.SimpleNamespace(models=PolicyAwareMockModels())

        # Primary 429 retries via secondary client on STRONG_MODEL without falling back to LITE_MODEL
        res1 = answer_query(
            "Bengaluru hotel limit?",
            session_id="sec_ok",
            mode="baseline",
            db_path=self.db_path,
            client=primary_429,
            secondary_client=secondary_ok,
            sleep_fn=lambda _: None,
        )
        self.assertFalse(res1["fallback_triggered"])
        self.assertEqual(res1["model_used"], STRONG_MODEL)

        # If both primary and secondary return 429 on STRONG_MODEL, fall back cleanly to LITE_MODEL
        res2 = answer_query(
            "Bengaluru hotel limit?",
            session_id="sec_both_429",
            mode="baseline",
            db_path=self.db_path,
            client=primary_429,
            secondary_client=primary_429,
            sleep_fn=lambda _: None,
        )
        self.assertTrue(res2["fallback_triggered"])
        self.assertEqual(res2["model_used"], LITE_MODEL)


def run_benchmark(live: bool = False) -> dict[str, Any]:
    """Run the 10-query Golden Evaluation Set across baseline and optimized modes."""
    client = None if live else types.SimpleNamespace(models=PolicyAwareMockModels())
    with tempfile.TemporaryDirectory() as td:
        db = pathlib.Path(td) / "bench.db"
        ingest_policies(POLICIES_PATH, db, client=client)

        results: dict[str, list[dict[str, Any]]] = {"baseline": [], "optimized": []}
        for mode in ("baseline", "optimized"):
            sid = f"bench_{mode}"
            for case in GOLDEN_BENCHMARK:
                res = answer_query(case["query"], session_id=sid, mode=mode, db_path=db, client=client)
                ans_lower = res["answer"].lower()
                cited_topics = [s["topic"] for s in res["sources"]]
                passed = (
                    all(term in ans_lower for term in case["must_contain"])
                    and not any(term in ans_lower for term in case.get("must_exclude", ()))
                    and case["expected_topic"] in cited_topics
                )
                if mode == "optimized":
                    if "expect_model" in case:
                        passed = passed and res["model_used"] == case["expect_model"]
                    if "expect_cache_hit" in case:
                        passed = passed and res["cache_hit"] == case["expect_cache_hit"]
                results[mode].append(
                    {
                        "query": case["query"],
                        "passed": passed,
                        "cost_inr": res["costs"]["total_cost_inr"],
                        "latency_ms": res["latency_ms"],
                        "cache_hit": res["cache_hit"],
                        "model_used": res["model_used"],
                        "prompt_tokens": res["tokens"]["prompt"],
                    }
                )

    summary = {}
    for mode in ("baseline", "optimized"):
        rows = results[mode]
        n = len(rows)
        acc = round(sum(1 for r in rows if r["passed"]) / n * 100.0, 1)
        avg_cost = sum(r["cost_inr"] for r in rows) / n
        total_cost = sum(r["cost_inr"] for r in rows)
        avg_lat = sum(r["latency_ms"] for r in rows) / n
        cache_rate = round(sum(1 for r in rows if r["cache_hit"]) / n * 100.0, 1)
        avg_prompt_tok = round(sum(r["prompt_tokens"] for r in rows) / n, 1)
        summary[mode] = {
            "accuracy_pct": acc,
            "avg_cost_inr": avg_cost,
            "total_cost_inr": total_cost,
            "avg_latency_ms": avg_lat,
            "cache_hit_pct": cache_rate,
            "avg_prompt_tokens": avg_prompt_tok,
        }

    savings_pct = round(
        (summary["baseline"]["total_cost_inr"] - summary["optimized"]["total_cost_inr"])
        / summary["baseline"]["total_cost_inr"]
        * 100.0,
        2,
    )
    summary["overall_savings_pct"] = savings_pct

    print("\n=== RECKON 10-Query Accuracy-vs-Cost Benchmark (Slide 5 Summary) ===")
    print(f"{'Metric':<28} {'Unoptimized Baseline':>22} {'RECKON Optimized':>22}")
    print("-" * 74)
    print(f"{'Policy Grounded Accuracy':<28} {summary['baseline']['accuracy_pct']:>21.1f}% {summary['optimized']['accuracy_pct']:>21.1f}%")
    print(f"{'Avg Cost / Turn (INR)':<28} {'₹' + format(summary['baseline']['avg_cost_inr'], '.4f'):>22} {'₹' + format(summary['optimized']['avg_cost_inr'], '.4f'):>22}")
    print(f"{'10-Turn Total Cost (INR)':<28} {'₹' + format(summary['baseline']['total_cost_inr'], '.4f'):>22} {'₹' + format(summary['optimized']['total_cost_inr'], '.4f'):>22}")
    print(f"{'Avg Prompt Tokens / Turn':<28} {summary['baseline']['avg_prompt_tokens']:>22.1f} {summary['optimized']['avg_prompt_tokens']:>22.1f}")
    print(f"{'Avg Latency (ms)':<28} {summary['baseline']['avg_latency_ms']:>22.2f} {summary['optimized']['avg_latency_ms']:>22.2f}")
    print(f"{'Semantic Cache Hit Rate':<28} {summary['baseline']['cache_hit_pct']:>21.1f}% {summary['optimized']['cache_hit_pct']:>21.1f}%")
    print(f"{'Overall Cost Savings':<28} {'0.00%':>22} {str(savings_pct) + '%':>22}")
    return summary


if __name__ == "__main__":
    live_flag = "--live" in sys.argv
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ReckonEvalTests)
    runner = unittest.TextTestRunner(verbosity=2)
    test_result = runner.run(suite)
    bench = run_benchmark(live=live_flag)
    if not test_result.wasSuccessful() or bench["optimized"]["accuracy_pct"] < 100.0:
        sys.exit(1)
