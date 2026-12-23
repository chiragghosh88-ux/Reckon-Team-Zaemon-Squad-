"""Accounting invariants independent of model latency or provider token counts."""
from contextlib import closing
from decimal import Decimal
import sqlite3
import unittest

from backend import engine


class FinOpsTests(unittest.TestCase):
    def test_only_local_context_changes_stage_06(self):
        for mode in ("baseline", "optimized"):
            def cost(context=15, prompt=200, embed=9):
                return engine._calculate_stage_costs(
                    mode=mode, model_used=engine.LITE_MODEL, cache_hit=False,
                    prompt_tokens=prompt, completion_tokens=12, embed_tokens=embed,
                    baseline_prompt_tokens=850, baseline_completion_tokens=38,
                    context_tokens=context,
                )
            original = cost()
            different = cost(context=1000)
            self.assertGreater(different["stage_06_context"], original["stage_06_context"])
            self.assertEqual(cost(context=0)["stage_06_context"], 0)
            self.assertEqual(cost(prompt=9000, embed=1000)["stage_06_context"], original["stage_06_context"])
            self.assertEqual(different["stage_07_llm"], original["stage_07_llm"])
            def change(stage):
                return Decimal(str(different[stage])) - Decimal(str(original[stage]))
            self.assertEqual(change("stage_06_context"), change("total_cost_inr"))
            estimated = original["baseline_stages"].values()
            self.assertEqual(sum(Decimal(str(v)) for v in estimated),
                             Decimal(str(original["baseline_equivalent_cost_inr"])))

    def test_old_context_counts_stay_unknown_after_migration(self):
        with closing(sqlite3.connect(":memory:")) as conn:
            conn.execute("CREATE TABLE cost_ledger(id INTEGER PRIMARY KEY, session_id TEXT, stage_06_context REAL)")
            conn.execute("INSERT INTO cost_ledger VALUES(1, 'existing', 0.00012345)")
            engine.init_engine_tables(conn)
            engine.init_engine_tables(conn)
            self.assertEqual(conn.execute("SELECT context_tokens, stage_06_context FROM cost_ledger").fetchone(),
                             (None, 0.00012345))
