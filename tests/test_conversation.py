"""Offline engine integration tests. Real SQLite, policy ingestion and retrieval."""
from __future__ import annotations

import asyncio
import contextlib
import sqlite3
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from test_eval_suite import PolicyAwareMockModels
from backend import engine
from backend.config import POLICIES_PATH
from backend.ingest import ingest_policies


FIELDS = {"active_topic", "intent", "city_tier", "city", "nights", "meal_days",
          "amount", "pending_slot", "policy_version"}


class ConversationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "chat.db"
        self.client = types.SimpleNamespace(models=PolicyAwareMockModels())
        ingest_policies(POLICIES_PATH, self.db, client=self.client)

    def ask(self, query, sid="employee"):
        response = engine.answer_query(query, sid, db_path=self.db, client=self.client)
        state = response["session_state"]
        self.assertEqual(set(state), FIELDS)
        self.assertTrue(state["policy_version"])
        self.assertEqual(engine.get_session_state(sid, self.db), state)
        return response

    def rows(self, sql):
        with contextlib.closing(sqlite3.connect(self.db)) as conn:
            return conn.execute(sql).fetchall()

    def test_hotel_clarification_and_tier_correction(self):
        with patch.object(self.client.models, "embed_content", side_effect=AssertionError), \
             patch.object(self.client.models, "generate_content", side_effect=AssertionError):
            q = self.ask("What is my hotel limit?")
            self.assertIn("Which city", q["answer"])
            self.assertNotIn("₹", q["answer"])
            self.assertEqual(q["session_state"]["pending_slot"], "city_tier")
            self.assertFalse(q["sources"])
            self.assertEqual(self.rows("SELECT count(*) FROM semantic_cache"), [(0,)])
            city = self.ask("Bengaluru")
            self.assertIn("₹6,500", city["answer"])
            self.assertNotIn("4,000", city["answer"])
            self.assertEqual(city["session_state"]["city"], "Bengaluru")
            self.assertIsNone(city["session_state"]["pending_slot"])
            first = self.ask("Three nights and three days of meals.")
            self.assertIn("₹23,100", first["answer"])
            self.assertIn("Finance", first["answer"])
            self.assertNotIn("Manager", first["answer"])
            corrected = self.ask("Actually, make it Tier-2")
            self.assertIn("₹15,600", corrected["answer"])
            self.assertIn("Manager", corrected["answer"])
            self.assertNotIn("Finance", corrected["answer"])
            state = corrected["session_state"]
            self.assertEqual((state["nights"], state["meal_days"], state["amount"]), (3, 3, 15600))
            self.assertEqual(state["city_tier"], "Tier-2")
            self.assertIsNone(state["city"])
            self.assertEqual([s["section_id"] for s in corrected["sources"]],
                             ["domestic_travel_stay", "approvals_payout"])
        self.assertEqual(self.rows("SELECT count(*),sum(stage_07_llm) FROM cost_ledger"), [(4, 0)])

    def test_missing_fields_are_asked_one_at_a_time(self):
        for question, missing in [
            ("What is my combined hotel and meal allowance?", "city_tier"),
            ("Mumbai", "nights"), ("three", "meal_days"), ("unsure", "meal_days")
        ]:
            result = self.ask(question)
            self.assertEqual(result["session_state"]["pending_slot"], missing)
            self.assertFalse(result["cache_hit"])
        self.assertIn("₹24,300", self.ask("4")["answer"])

    def test_hotel_nights_are_independent_of_meal_days(self):
        q = self.ask("For 3 nights in Bengaluru hotel plus daily meals, what is the total and who approves?")
        self.assertEqual(q["session_state"]["pending_slot"], "meal_days")
        self.assertIn("₹24,300", self.ask("Four days of meals.")["answer"])
        self.assertIn("₹17,800", self.ask("Actually, two nights")["answer"])
        self.assertIn("₹13,000", self.ask("No meals")["answer"])

    def test_approval_boundaries_and_amount_correction(self):
        self.assertEqual(self.ask("Who approves my claim?")["session_state"]["pending_slot"], "amount")
        for query, approval in [("1499.99", "Automatic"), ("₹1,500", "Manager"),
                                ("20,000", "Manager"), ("Sorry, I meant ₹20,000.01", "Finance")]:
            self.assertIn(approval, self.ask(query)["answer"])

    def test_hotel_only_followups(self):
        self.assertIn("₹6,500", self.ask("One night in Mumbai. What is my cap?")["answer"])
        self.assertIn("₹13,000", self.ask("What about two nights?")["answer"])
        self.assertIn("₹8,000", self.ask("Change the destination to Tier-2 for those two nights.")["answer"])
        self.assertIn("₹4,000", self.ask("What about one night?")["answer"])

    def test_topic_change_cancels_pending_slot(self):
        self.ask("What is my hotel limit?")
        reply = self.ask("Forget the trip. What is the broadband limit?")
        self.assertIn("1,200", reply["answer"])
        self.assertIsNone(reply["session_state"]["pending_slot"])
        self.assertEqual(reply["session_state"]["intent"], "broadband")
        self.ask("I have a ₹26,000 course. Is VP approval required?")
        q = self.ask("Separate question. Who approves my new travel claim?")
        self.assertIsNone(q["session_state"]["amount"])
        self.assertEqual(q["session_state"]["pending_slot"], "amount")
        self.assertIn("Automatic", self.ask("₹1,200")["answer"])

    def test_amount_only_replies_retain_category(self):
        self.assertIn("does not meet", self.ask("Is my ₹500 single commute bill large enough?")["answer"])
        self.assertIn("meets", self.ask("What if it is ₹501?")["answer"])
        self.assertIn("not required", self.ask("Does my ₹25,000 course need the VP?")["answer"])
        self.assertIn("is required", self.ask("What about ₹25,001?")["answer"])

    def test_comparison_is_not_a_personalized_request(self):
        result = self.ask("Compare both domestic hotel tiers per night.")
        self.assertIn("6,500", result["answer"])
        self.assertIn("4,000", result["answer"])
        self.assertIsNone(result["session_state"]["pending_slot"])

    def test_unknown_destination_drops_old_tier_and_preserves_counts(self):
        self.ask("Three nights plus three meal days in Mumbai")
        reply = self.ask("Change the destination to an unlisted city")
        self.assertIsNone(reply["session_state"]["city_tier"])
        self.assertIsNone(reply["session_state"]["amount"])
        self.assertEqual(reply["session_state"]["pending_slot"], "city_tier")
        self.assertIn("₹15,600", self.ask("Tier 2")["answer"])

    def test_starting_over_does_not_reuse_a_trip(self):
        self.ask("3 nights and 3 days of meals in Delhi")
        reply = self.ask("New trip. What is my hotel limit?")
        s = reply["session_state"]
        self.assertEqual(s["pending_slot"], "city_tier")
        for name in ("nights", "meal_days", "city", "city_tier", "amount"):
            self.assertIsNone(s[name])

    def test_hotel_budget_requires_nights_and_rejects_zero(self):
        question = self.ask("How much hotel budget do I get for my stay in Delhi?")
        self.assertEqual(question["session_state"]["pending_slot"], "nights")
        self.assertEqual(self.ask("0")["session_state"]["pending_slot"], "nights")
        self.assertIn("₹13,000", self.ask("Two nights.")["answer"])

    def test_changing_only_meal_days_can_change_approval(self):
        self.ask("Tier-2 hotel for 4 nights and 3 days of meals")
        self.assertIn("Finance approval", self.ask("Actually 4 days")["answer"])
        reply = self.ask("Make it 3 days instead")
        self.assertIn("Manager approval", reply["answer"])
        self.assertIn("19,600", reply["answer"])

    def test_two_sessions_identical_followup_different_limits(self):
        self.ask("Hotel cap in Delhi?", "a")
        self.ask("Hotel cap in Tier-2?", "b")
        for sid, amount in [("a", 13000), ("b", 8000)]:
            result = self.ask("What about two nights?", sid)
            self.assertEqual(result["session_state"]["amount"], amount)
            self.assertFalse(result["cache_hit"])

    def test_semantic_hit_requires_same_resolved_city(self):
        # This is the embedding-backed path, not an exact calculator response.
        for sid, city, hit in [("a", "Delhi", False), ("b", "Mumbai", False), ("c", "Delhi", True)]:
            self.ask(f"What is the hotel cap in {city}?", sid)
            result = self.ask("What about receipts for that?", sid)
            self.assertEqual(result["session_state"]["city"], city)
            self.assertGreater(result["tokens"]["embed"], 0)
            self.assertEqual(result["cache_hit"], hit)
            self.assertEqual(result["model_used"] == "semantic_cache", hit)

    def test_all_resolved_fields_and_raw_guards_participate_in_signature(self):
        state = self.ask("3 nights in Delhi plus 3 meal days")["session_state"]
        base = engine._extract_cache_signature("What about that?", state)
        for key in FIELDS:
            with self.subTest(key=key):
                other = dict(state, **{key: "changed"})
                self.assertNotEqual(base, engine._extract_cache_signature("What about that?", other))
        for changed_query in ["What about 20?", "What about not doing that?"]:
            self.assertNotEqual(base, engine._extract_cache_signature(changed_query, state))

    def test_policy_change_reprices_active_trip_and_invalidates_faq(self):
        question = "Hotel limit in Bengaluru?"
        original = self.ask(question)
        self.assertTrue(self.ask(question)["cache_hit"])
        self.ask("Three nights and three meal days")
        new_policy = self.db.with_suffix(".md")
        new_policy.write_text(POLICIES_PATH.read_text(encoding="utf8").replace("6,500", "7,000"), encoding="utf8")
        ingest_policies(new_policy, self.db, client=self.client)
        revised = self.ask("Actually make it Mumbai")
        self.assertEqual(revised["session_state"]["amount"], 24600)
        self.assertNotEqual(original["session_state"]["policy_version"], revised["session_state"]["policy_version"])
        updated = self.ask(question, "other")
        self.assertFalse(updated["cache_hit"])
        self.assertIn("7,000", updated["answer"])

    def test_missing_policy_never_guesses_amount(self):
        with contextlib.closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute("DELETE FROM chunks WHERE section_id='domestic_travel_stay'")
        result = self.ask("Two nights in Delhi")
        self.assertNotIn("₹", result["answer"])
        self.assertIn("HR", result["answer"])
        self.assertEqual(self.rows("SELECT count(*) FROM semantic_cache"), [(0,)])

    def test_legacy_database_migrates_without_reusing_unscoped_answers(self):
        with contextlib.closing(sqlite3.connect(self.db)) as conn, conn:
            conn.executescript("""
                CREATE TABLE session_state(session_id TEXT PRIMARY KEY, active_topic TEXT,
                    city_tier TEXT, amount REAL, updated_at TEXT DEFAULT CURRENT_TIMESTAMP);
                INSERT INTO session_state VALUES ('old','Domestic Travel & Stay','Metro',500,CURRENT_TIMESTAMP);
                CREATE TABLE semantic_cache(id INTEGER PRIMARY KEY, active_topic TEXT, query_text TEXT,
                    query_embedding BLOB, answer TEXT, policy_hashes_json TEXT, sources_json TEXT,
                    model_used TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
                INSERT INTO semantic_cache VALUES (1,'Domestic Travel & Stay','Hotel limit?',X'',
                    'obsolete','{}','[]','old',CURRENT_TIMESTAMP);
            """)
        self.assertEqual(engine.get_session_state("old", self.db)["amount"], 500)
        reply = self.ask("Hotel limit?", "old")
        self.assertFalse(reply["cache_hit"])
        self.assertIn("6,500", reply["answer"])
        self.assertTrue(self.ask("Hotel limit?", "old")["cache_hit"])
        self.assertEqual(self.rows("SELECT count(*) FROM semantic_cache WHERE signature IS NULL"), [(1,)])

    def test_dual_mode_and_reset_are_isolated(self):
        for question in ("What is my hotel limit?", "Delhi"):
            dual = asyncio.run(engine.run_dual_chat("pair", question, self.db, self.client))
            self.assertEqual(dual["optimized"]["session_id"], "pair__optimized")
            self.assertEqual(dual["baseline"]["session_id"], "pair__baseline")
        self.assertIn("6,500", dual["optimized"]["answer"])
        self.ask("Hotel limit?", "unrelated")
        reset = engine.reset_session_or_all("pair", db_path=self.db)
        self.assertEqual(reset["state"], dict.fromkeys(FIELDS))
        self.assertEqual(engine.get_session_state("unrelated", self.db)["pending_slot"], "city_tier")


if __name__ == "__main__":
    unittest.main(verbosity=2)
