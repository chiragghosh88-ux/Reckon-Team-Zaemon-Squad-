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


@pytest.mark.parametrize("query", [
    "bhai london jaana hai 4 raat hotel aur 5 din khana ka limit batao, aur bangalore return flight ₹45k hai. total approval kiske paas jayega?",
    "flight from Bangalore to London 4 raatein hotel aur 5 din khaane, return flight 45k total approval?",
])
def test_flight_is_not_a_second_stay(app, query):
    result = dual(app, query)["optimized"]
    leg, = result["state"]["legs"]
    assert (leg["city"], leg["hotel_nights"], leg["meal_days"], leg["transport"]) == ("London", 4, 5, 45000)
    assert result["state"]["amount"] == 124000
    for text in ("₹64,000", "₹15,000", "₹45,000", "₹124,000", "Finance", "advance approval"):
        assert text in result["answer"]
    assert result["model_used"] == "python_calculator" and len(result["stages"]) == 8


def test_stay_comparison_does_not_aggregate(app):
    result = dual(app, "Compare my reimbursement eligibility if I stay 2 nights in Mumbai vs. 2 nights in Lucknow with 3 meal days each, and show which policy clause applies.")["optimized"]
    assert result["state"]["amount"] is None and not result["state"].get("legs")
    assert result["answer"].count("Manager approval") == 2
    assert result["answer"].count("3 meal days ₹3,600") == 2
    for text in ("Mumbai / Tier-1", "Lucknow / Tier-2", "₹16,600", "₹11,600", "Difference: ₹5,000"):
        assert text in result["answer"]
    assert {r["topic"] for r in result["citations"]} == {"Domestic Travel & Stay", "Approvals & Payout"}
    assert result["model_used"] == "python_calculator" and len(result["stages"]) == 8


KOLKATA_VIA_HYDERABAD = ("I'm flying to Kolkata (Tier 1) via Hyderabad for a 2-night stay with "
                         "3 meal days, return flight ₹11,500. What's my eligible reimbursement?")


@pytest.mark.parametrize("cue", ["via", "through", "layover in", "transit via", "stopover in",
                                 "connecting through", "from", "flight from"])
def test_transit_airport_is_not_a_stay(cue):
    text = itinerary.stay_text(KOLKATA_VIA_HYDERABAD.replace("via", cue))
    leg, = itinerary.flight_stay(text)
    assert (leg["city"], leg["tier_or_country"]) == ("Kolkata", "Metro")
    assert (leg["hotel_nights"], leg["meal_days"], leg["transport"]) == (2, 3, 11500)


def test_transit_with_own_overnight_stay():
    text = itinerary.stay_text("via Pune for 1 night, then Delhi for 2 nights")
    assert [leg["city"] for leg in itinerary.parse_legs(text, {})] == ["Pune", "Delhi"]


def test_kolkata_via_hyderabad_dual(app):
    result = dual(app, KOLKATA_VIA_HYDERABAD)["optimized"]
    state = result["state"]
    assert (state["city"], state["city_tier"], state["nights"], state["meal_days"]) == ("Kolkata", "Metro", 2, 3)
    assert "Please list each city" not in result["answer"]
    assert len(result["stages"]) == 8
    stay = dual(app, KOLKATA_VIA_HYDERABAD.replace(", return flight ₹11,500", ""))["optimized"]
    assert stay["state"]["amount"] == 16600
    assert "Manager approval" in stay["answer"]
