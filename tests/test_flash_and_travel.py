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


def test_reserve_flash_priced_and_reused(monkeypatch):
    health = engine.FlashHealth()
    calls = []

    def serve(client, model, prompt, system, timeout):
        calls.append(model)
        if model != config.RESERVE_FLASH:
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        return SimpleNamespace(text="Answered", usage_metadata=SimpleNamespace(
            prompt_token_count=100, candidates_token_count=12, thoughts_token_count=3))

    monkeypatch.setattr(engine, "_call_generate_with_timeout", serve)
    for _ in range(2):
        result = engine._generate_with_retry_and_fallback(
            object(), config.DUAL_BASELINE_MODEL, "hotel", "policy", secondary_client=object(),
            health=health, standard_backup=True, allow_fallback=False, sleep_fn=lambda _: None)
        assert result[:4] == ("Answered", config.RESERVE_FLASH, 100, 15)
    assert calls == [config.DUAL_BASELINE_MODEL]*2 + [config.DUAL_BACKUP_MODEL]*2 + [config.RESERVE_FLASH]*2
    costs = engine._calculate_stage_costs(
        mode="baseline", model_used=config.RESERVE_FLASH, cache_hit=False, prompt_tokens=100,
        completion_tokens=15, embed_tokens=0, context_tokens=0, baseline_prompt_tokens=100,
        baseline_completion_tokens=15)
    assert costs["stage_07_llm"] == round((100*0.50 + 15*3.00)*config.USD_TO_INR/1e6, 8)


def test_first_three_failures_do_not_poison_later_comparisons(app, monkeypatch):
    from tests.test_pipeline import recovered_dual
    monkeypatch.setattr(engine, "_flash_health", engine.FlashHealth())
    with patch.object(app.models, "generate_content", side_effect=RuntimeError("429 RESOURCE_EXHAUSTED")):
        for city in ("Chennai", "Kolkata", "Mumbai"):
            pair = recovered_dual(app, f"Hotel limit in {city}?")
            base = pair["baseline"]
            assert "Estimate only" in base["answer"]
            assert base["outage_projection"]["estimated_input_tokens"] > 0
            assert base["total_turn_cost_inr"] is pair["savings_pct"] is None
    ledger = app.ledger(app.a)
    assert ledger["dual_summary"]["excluded_rows"] == 6
    assert ledger["dual_summary"]["baseline_ledger"]["turn_count"] == 0
    good = recovered_dual(app, "Monthly broadband reimbursement limit?")
    ledger = app.ledger(app.a)
    assert ledger["summary"]["total_turns"] == 8
    ds = ledger["dual_summary"]
    assert ds["comparable"] and ds["excluded_rows"] == 6
    assert ds["net_saved_inr"] == good["delta_inr"]
    for side in ("baseline", "optimized"):
        assert ds[side+"_ledger"]["total_cost_inr"] == good[side]["total_turn_cost_inr"]


def test_quota_pause_is_per_key_recovers_and_does_not_leak_provider_messages(monkeypatch):
    primary, secondary = object(), object()
    health = engine.FlashHealth()
    calls = []

    def serve(client, *args):
        calls.append(client)
        if client is primary and len(calls) == 1:
            raise RuntimeError("429 FreeTier RequestsPerDay limit: 0, arbitrary private data")
        return SimpleNamespace(text="OK", usage_metadata=SimpleNamespace(
            prompt_token_count=100, candidates_token_count=12))

    monkeypatch.setattr(engine, "_call_generate_with_timeout", serve)
    events = engine.Counter()
    with patch.object(engine.time, "monotonic", return_value=10) as clock:
        for now in (10, 15, 71):
            clock.return_value = now
            result = engine._generate_with_retry_and_fallback(
                primary, config.DUAL_BASELINE_MODEL, "hotel", "policy", secondary_client=secondary,
                health=health, standard_backup=True, allow_fallback=False, events=events)
            assert result[1] == config.DUAL_BASELINE_MODEL
    assert calls == [primary, secondary, secondary, primary]
    assert events["quota_daily"] == events["quota_zero"] == events["quota_free_tier"] == 1
    assert events["cooldown_skips"] == 1
    assert "private" not in str(events)


def test_quota_retry_after_is_bounded_and_transient_failures_stay_retryable():
    events = engine.Counter()
    assert engine._record_provider_error(events, RuntimeError("429 RequestsPerMinute retry in 7.4s")) == 8
    assert events["quota_minute"] == 1
    assert engine._record_provider_error(events, RuntimeError("429 retry in 200s")) == 60
    assert engine._record_provider_error(events, RuntimeError("503 UNAVAILABLE")) == 0


def test_dual_complex_flash_vs_simple_lite_pricing(app):
    for question, model, rates in (
        ("What is my monthly broadband cap?", config.DUAL_OPTIMIZED_MODEL,
         (config.FAST_INPUT_PER_1M, config.FAST_OUTPUT_PER_1M)),
        ("Can I claim broadband and gym?", config.DUAL_BASELINE_MODEL,
         (config.BASELINE_INPUT_PER_1M, config.BASELINE_OUTPUT_PER_1M)),
    ):
        pair = dual(app, question)
        assert pair["baseline"]["model_used"] == config.DUAL_BASELINE_MODEL
        arm = pair["optimized"]
        assert arm["routed_model"] == arm["model_used"] == model
        tokens = arm["tokens"]
        expected = (tokens["prompt"] * rates[0] + tokens["completion"] * rates[1]) / 1e6
        assert arm["cost_breakdown_inr"]["stage_07_llm"] == round(expected, 8)
        assert len(arm["stages"]) == 8


def test_dual_complex_only_reckon_can_degrade_to_lite(app):
    original = app.models.generate_content

    def serve(*args, **kwargs):
        if kwargs["model"] == config.DUAL_BASELINE_MODEL:
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        return original(*args, **kwargs)

    with patch.object(app.models, "generate_content", side_effect=serve):
        pair = dual(app, "Can I claim broadband and gym?")
    assert pair["baseline"]["model_used"] == config.DUAL_BACKUP_MODEL
    arm = pair["optimized"]
    assert arm["routed_model"] == config.DUAL_BASELINE_MODEL
    assert arm["model_used"] == config.DUAL_OPTIMIZED_MODEL
    assert arm["fallback_triggered"]
