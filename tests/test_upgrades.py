"""Offline API checks using isolated SQLite indexes and a metered Gemini fixture."""
from datetime import date
from decimal import Decimal
from unittest.mock import patch

import pytest

from backend import finops, itinerary, policy_store
from tests.test_pipeline import app, dual


def upload(app, text):
    response = app.http.post("/api/policies/upload", headers=app.admin, json={"content": text})
    assert response.status_code == 200, response.text
    return response.json()


def test_ordered_legs_and_edit(app):
    result = dual(app, "Mumbai 2 nights and 3 meal days; Jaipur 1 night and 2 meal days")["optimized"]
    assert result["state"]["amount"] == 23000
    assert "Finance approval" in result["answer"]
    assert "16,600" in result["answer"] and "6,400" in result["answer"]
    updated = dual(app, "Change leg 1 to 1 night")["optimized"]
    assert updated["state"]["amount"] == 16500 and "Manager approval" in updated["answer"]
    assert updated["state"]["legs"][1] == result["state"]["legs"][1]


def test_structured_mixed_legs_and_transport(app):
    legs = [dict(city="Mumbai", tier_or_country="Tier-1", hotel_nights=1, meal_days=2, transport=900),
            dict(city="London", tier_or_country="UK", hotel_nights=1, meal_days=1)]
    body = dict(query="Calculate my trip", legs=legs, session_id="alice")
    def submit():
        return app.http.post("/api/chat/dual", headers=app.a, json=body).json()["optimized"]
    assert submit()["status"] == "policy_missing"
    upload(app, app.original.replace("Tier-2 cities", "transport cap ₹500/leg; Tier-2 cities"))
    result = submit()
    assert result["state"]["amount"] == 6500 + 2400 + 500 + 16000 + 3000
    assert "Finance approval" in result["answer"]


def test_fail_closed_before_provider(app):
    with patch.object(app.models, "generate_content", side_effect=AssertionError):
        for question, field in [("Hotel in Atlantis", "atlantis"), ("Dental reimbursement limit?", "dental"),
                                ("Tier 3 hotel rate?", "tier"), ("Hotel in Peru", "peru"),
                                ("Hotel in Mumbai", "document")]:
            if field == "document":
                app.policy.unlink()
            pair = dual(app, question)
            for name in ("baseline", "optimized"):
                arm = pair[name]
                assert arm["status"] == "policy_missing" and field in arm["missing_parameter"].lower()
                assert "₹" not in arm["answer"] and "HR/Finance" in arm["answer"]


def test_dual_reconciles_and_rejects_bad_data(app, caplog):
    pair = dual(app, "What is my monthly broadband cap?")
    totals = []
    for name in ("baseline", "optimized"):
        arm = pair[name]
        assert tuple(arm["stages"]) == finops.LABELS
        amount = sum(Decimal(str(s["cost_inr"])) for s in arm["stages"].values())
        assert amount == Decimal(str(arm["total_turn_cost_inr"]))
        totals.append(amount)
    assert totals[0]-totals[1] == Decimal(str(pair["savings_inr"]))
    assert finops.savings(Decimal(0), Decimal(1)) == (-1, 0.0)
    costs = dict(arm["cost_breakdown_inr"], total_cost_inr=0)
    for tokens, latency in [(arm["tokens"], 1), (dict(arm["tokens"], prompt=-1), 1), (arm["tokens"], -1)]:
        with pytest.raises(ValueError):
            finops.reconcile(costs, tokens, latency)
    assert {getattr(r, "field", None) for r in caplog.records} >= {"total_cost_inr", "prompt", "latency_ms"}


def test_rollback_restores_index_and_invalidates(app):
    def versions():
        return app.http.get("/api/policies/versions", headers=app.admin).json()
    old = versions()[0]
    path = "/api/policies/" + old["policy_version_id"] + "/rollback"
    assert app.http.post(path).status_code == 401
    question = "Hotel limit in Mumbai?"
    app.query(app.a, question)
    assert upload(app, app.original.replace("6,500", "7,000"))["stale_cache_evicted"] == 1
    assert "7,000" in app.query(app.a, question)["answer"]
    with patch.object(app.models, "embed_content", side_effect=AssertionError):
        assert app.http.post(path, headers=app.admin).json()["stale_cache_evicted"] == 1
        restored = app.query(app.a, question)
    assert not restored["cache_hit"] and "6,500" in restored["answer"]
    assert [v for v in versions() if v["active"]] == [old]
    assert app.http.get("/api/admin/cache", headers=app.admin).json()["eviction_reasons"]["policy_version_change"] == 2


def test_explicit_bypasses(app):
    def check(arm, reason):
        for key in ("04_retrieval", "05_reranking", "07_llm_inference"):
            stage = arm["stages"][key]
            assert stage["cost_inr"] == 0 and stage["executed"] is False and stage["reason"] == reason
    greeting = dual(app, "hi")
    for side in ("baseline", "optimized"):
        check(greeting[side], "greeting_short_circuit")
    check(app.query(app.a, "2 nights in Mumbai"), "deterministic_bypass")
    app.query(app.b, "Hotel limit in Jaipur?")
    check(app.query(app.b, "Hotel limit in Jaipur?"), "cache_hit")


def test_bounded_cache(app, monkeypatch):
    monkeypatch.setattr(policy_store, "MAX_SIZE", 1)
    url = "/api/admin/cache"
    assert app.http.get(url).status_code == 401
    for city in ("Mumbai", "Mumbai", "Jaipur"):
        app.query(app.a, f"Hotel limit in {city}?")
    stats = app.http.get(url, headers=app.admin).json()
    assert stats["hits"] == 1 and stats["misses"] == 2
    assert stats["current_size"] == stats["max_size"] == stats["eviction_reasons"]["lru_capacity"] == 1
    monkeypatch.setattr(policy_store, "TTL_SECONDS", 0)
    stats = app.http.get(url, headers=app.admin).json()
    assert stats["current_size"] == 0 and stats["eviction_reasons"]["ttl_expired"] == 1
    assert stats["evictions"] == 2


def test_dates_and_effective_window(app, monkeypatch):
    monkeypatch.setattr(itinerary, "today", lambda: date(2026, 12, 27))
    for value in ("27th December", "27 Dec", "Dec 27", "today", "27/12/2026"):
        assert itinerary.dates(value) == ["2026-12-27"]
    assert itinerary.dates("tomorrow") == ["2026-12-28"]
    result = app.query(app.a, "Hotel in Mumbai from 27th December to 30 Dec")
    assert result["state"]["dates"] == ["2026-12-27", "2026-12-30"]
    assert result["state"]["amount"] == 19500
    assert "exceed" in app.query(app.a, "Actually make it 5 nights")["answer"]
    upload(app, app.original + "\nEffective until: 2026-12-29\n")
    assert app.query(app.b, "Hotel in Mumbai on 30 Dec")["status"] == "policy_missing"
