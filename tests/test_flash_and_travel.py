"""Regression tests for dated eligibility, unsupported travel, and Flash recovery."""
from datetime import date
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from backend import config, engine, itinerary
from tests.test_pipeline import app, dual

DATED = ("I'm starting a 3-night Tier 1 trip to Bengaluru today, 27th December, "
         "and returning on 30th December. Check my trip span and policy eligibility.")
POLAR = ("What is the exact nightly hotel cap and meal per-diem for a 3-day business "
         "trip to Antarctica (Research Station) with helicopter charter?")


def test_dated_trip_eligibility(app, monkeypatch):
    monkeypatch.setattr(itinerary, "today", lambda: date(2026, 12, 27))
    with patch.object(app.models, "generate_content", wraps=app.models.generate_content) as generate:
        pair = dual(app, DATED)
    assert generate.call_count == 1
    assert "2026-12-30" in generate.call_args.kwargs["contents"]
    arm = pair["optimized"]
    assert arm["trip_span"] == dict(start_date="2026-12-27", end_date="2026-12-30", nights=3, days=4)
    assert arm["state"]["dates"] == ["2026-12-27", "2026-12-30"]
    assert arm["state"]["amount"] == 19500 and arm["state"]["meal_days"] is None
    assert arm["tokens"]["prompt"] == 0
    for phrase in ("start_date: 2026-12-27", "end_date: 2026-12-30", "3 nights / 4 days",
                   "Tier-1 (Metro)", "₹6,500", "₹19,500", "₹1,200"):
        assert phrase in arm["answer"]


def test_missing_meal_rule_preserves_span(app):
    policy = app.original.replace("daily meals ₹1,200/day", "daily meals unspecified")
    assert policy != app.original
    assert app.http.post("/api/policies/upload", headers=app.admin, json={"content":policy}).is_success
    arm = dual(app, DATED)["optimized"]
    assert arm["status"] == "policy_missing" and "daily meals" in arm["answer"]
    assert "3 nights / 4 days" in arm["answer"] and "₹" not in arm["answer"]


@pytest.mark.parametrize("query,missing", [
    (POLAR, "Antarctica / helicopter charter"),
    ("Flight from Mumbai to Atlantis (Island)", "Atlantis"),
    ("Hotel in Jaipur with helicopter charter", "helicopter charter"),
    ("Travel expense in New Zealand with private jet", "New Zealand / private jet"),
])
def test_no_previous_city_or_model_for_unsupported_trip(app, query, missing):
    dual(app, DATED)
    with patch.object(app.models, "generate_content", side_effect=AssertionError), \
            patch.object(app.models, "embed_content", side_effect=AssertionError):
        pair = dual(app, query)
    for side in ("baseline", "optimized"):
        arm = pair[side]
        assert arm["status"] == "policy_missing" and arm["missing_parameter"] == missing
        assert missing in arm["answer"] and "HR/Finance" in arm["answer"] and "upload" in arm["answer"]
        assert not any(symbol in arm["answer"] for symbol in ("₹", "$", "INR", "USD"))
        assert arm["state"]["amount"] is None and arm["state"]["city"] is None


def test_backup_timeout_after_key_switch_still_retries():
    first, second = object(), object()
    calls, pauses = [], []

    def generate(client, model, prompt, system, timeout):
        calls.append((client, model, timeout))
        if client is first or model == config.DUAL_BASELINE_MODEL:
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        if len(calls) == 4:
            raise TimeoutError()
        return SimpleNamespace(text="OK", usage_metadata=SimpleNamespace(
            prompt_token_count=110, candidates_token_count=12))

    with patch.object(engine, "_call_generate_with_timeout", side_effect=generate):
        result = engine._generate_with_retry_and_fallback(
            first, config.DUAL_BASELINE_MODEL, "test", "policy", standard_backup=True,
            secondary_client=second, allow_fallback=False, sleep_fn=pauses.append)
    assert result == ("OK", config.DUAL_BACKUP_MODEL, 110, 12, True)
    assert len(calls) == 5 and calls[-1][0] is second and calls[-1][2] >= 10000
    assert pauses and all(0 < pause <= 1 for pause in pauses)


def test_stream_skips_unavailable_baseline_but_keeps_usage(app, monkeypatch):
    original = app.models.generate_content

    def generate(model, **kwargs):
        if model == config.DUAL_OPTIMIZED_MODEL:
            return original(model=model, **kwargs)
        assert kwargs["config"].http_options.retry_options.attempts == 1
        raise RuntimeError("429 RESOURCE_EXHAUSTED")

    monkeypatch.setattr(app.models, "generate_content", generate)
    response = app.http.post("/api/chat/dual", headers=app.a, json=dict(
        session_id="alice", query="What is my monthly broadband cap?", stream=True,
        local_fallback=True, allow_partial=True))
    pair = json.loads(response.text.splitlines()[-1])
    base = pair["baseline"]
    assert base["unavailable"] and base["model_used"] == "local_fallback"
    assert base["answer"].startswith("Baseline unavailable — comparison skipped")
    assert base["total_turn_cost_inr"] is base["cost_breakdown_inr"] is None
    assert base["local_cost_inr"] > 0 and len(base["stages"]) == 8
    assert pair["delta_inr"] is pair["savings_pct"] is None
    assert pair["optimized"]["tokens"]["prompt"] > 0
    assert not app.ledger(app.a)["dual_summary"]["comparable"]
