"""Offline request-level credential rotation and actual Dual Race spend."""
from collections import Counter, defaultdict
import json
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from backend import config, engine, gemini_keys, main
from tests.test_pipeline import app, recovered_dual


@pytest.fixture
def keys(monkeypatch):
    for name in ("GEMINI_API_KEY", "BASELINE_GEMINI_API_KEY", "GEMINI_API_KEY_2",
                 "GEMINI_API_KEYS", "GEMINI_API_KEY_SECONDARY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", " fake-first ")
    monkeypatch.setenv("BASELINE_GEMINI_API_KEY", "fake-base")
    monkeypatch.setenv("GEMINI_API_KEY_2", "fake-second")
    monkeypatch.setenv("GEMINI_API_KEYS", " , fake-second, fake-third, fake-first, ,fake-base,")
    monkeypatch.setattr(engine, "_flash_health", engine.FlashHealth())
    monkeypatch.setattr(main, "run_dual_chat", engine.run_dual_chat)


def test_key_order_dedup_and_legacy_alias(keys, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY_SECONDARY", " fake-second ")
    assert gemini_keys.ordered_keys("baseline") == ("fake-base", "fake-first", "fake-second", "fake-third")
    assert gemini_keys.ordered_keys() == ("fake-first", "fake-second", "fake-third", "fake-base")
    for name in ("GEMINI_API_KEY", "BASELINE_GEMINI_API_KEY", "GEMINI_API_KEY_2"):
        monkeypatch.delenv(name)
    monkeypatch.setenv("GEMINI_API_KEY_SECONDARY", " ")
    assert gemini_keys.ordered_keys() == ("fake-second", "fake-third", "fake-first", "fake-base")


def test_dual_rotates_on_429_same_request_per_arm(app, keys, monkeypatch, caplog):
    caplog.set_level("INFO", logger="reckon.gemini")
    calls = defaultdict(list)
    embeds = Mock(side_effect=app.models.embed_content)

    def client(api_key):
        def generate(model, contents, config):
            assert config.http_options.retry_options.attempts == 1
            calls[model].append((api_key, contents, config.system_instruction))
            if len(calls[model]) == 1:
                raise RuntimeError(f"429 RESOURCE_EXHAUSTED {api_key}")
            return app.models.generate_content(model, contents, config)
        return SimpleNamespace(models=SimpleNamespace(generate_content=generate, embed_content=embeds))

    monkeypatch.setattr(gemini_keys.genai, "Client", client)
    pair = recovered_dual(app, "What is my monthly broadband cap?")
    assert embeds.call_count == 1
    for mode, model, order in (
        ("baseline", config.DUAL_BASELINE_MODEL, ["fake-base", "fake-first"]),
        ("optimized", config.DUAL_OPTIMIZED_MODEL, ["fake-first", "fake-second"]),
    ):
        assert [entry[0] for entry in calls[model]] == order
        assert calls[model][0][1:] == calls[model][1][1:]
        arm = pair[mode]
        assert arm["model_used"] == model and not arm["fallback_triggered"]
        assert arm["provider_events"]["secondary_switches"] == 1
        assert arm["provider_events"][mode + "_key_slot_backup"] == 1
        assert arm["cost_breakdown_inr"]["stage_07_llm"] > 0
    assert "key_slot=backup" in caplog.text
    assert "fake-" not in caplog.text + json.dumps(pair)
    assert pair["savings_inr"] == round(
        pair["baseline"]["total_turn_cost_inr"] - pair["optimized"]["total_turn_cost_inr"], 8)


@pytest.mark.parametrize("standard", [True, False])
@pytest.mark.parametrize("error", [TimeoutError(), httpx.ReadTimeout("read"),
                                   RuntimeError("quota exceeded"), RuntimeError("502 Bad Gateway")])
def test_rotation_precedes_sleep_or_model_switch(monkeypatch, standard, error):
    model = config.DUAL_BASELINE_MODEL if standard else config.DUAL_OPTIMIZED_MODEL
    request = Mock(side_effect=[error, RuntimeError("500 INTERNAL"), SimpleNamespace(text="OK")])
    monkeypatch.setattr(engine, "_call_generate_with_timeout", request)
    sleep = Mock()
    result = engine._generate_with_retry_and_fallback(
        "one", model, "question", "policy", backups=("two", "three"),
        standard_backup=standard, allow_fallback=False, sleep_fn=sleep, max_retries=0)
    assert [c.args[:4] for c in request.call_args_list] == [
        (key, model, "question", "policy") for key in ("one", "two", "three")]
    assert result[:2] == ("OK", model)
    sleep.assert_not_called()


def test_baseline_timeout_reserves_time_for_backup(monkeypatch):
    now = [100.]
    calls = []
    monkeypatch.setattr(engine.time, "monotonic", lambda: now[0])

    def request(client, model, prompt, system, timeout):
        calls.append((client, model))
        if client == "one":
            now[0] += timeout / 1000
            raise TimeoutError()
        return SimpleNamespace(text="OK")

    monkeypatch.setattr(engine, "_call_generate_with_timeout", request)
    model = config.DUAL_BASELINE_MODEL
    engine._generate_with_retry_and_fallback("one", model, "x", "y", standard_backup=True,
                                             secondary_client="two", allow_fallback=False)
    assert calls == [("one", model), ("two", model)]


def test_embedding_rotation_and_non_retryable_errors(monkeypatch):
    events = Counter()
    request = Mock(side_effect=[RuntimeError("503"), "vector", RuntimeError("400 bad input")])
    monkeypatch.setattr(engine, "embed_text", request)
    assert engine._embed_query("x", ("one", "two"), events)[0] == "vector"
    assert events["embedding_key_slot_backup"] == 1
    with pytest.raises(RuntimeError, match="400"):
        engine._embed_query("x", ("one", "two"), events)
    assert request.call_count == 3


def test_all_baseline_keys_fail_reckon_keeps_cost(app, keys, monkeypatch):
    attempted = defaultdict(list)

    def client(api_key):
        def generate(model, **kwargs):
            attempted[model].append(api_key)
            if model != config.DUAL_OPTIMIZED_MODEL:
                raise RuntimeError("429 RESOURCE_EXHAUSTED")
            return app.models.generate_content(model=model, **kwargs)
        return SimpleNamespace(models=SimpleNamespace(
            embed_content=app.models.embed_content, generate_content=generate))

    monkeypatch.setattr(gemini_keys.genai, "Client", client)
    response = app.http.post("/api/chat/dual", headers=app.a, json=dict(
        session_id="alice", query="What is my monthly broadband cap?", stream=True,
        local_fallback=True, allow_partial=True))
    assert response.status_code == 200
    pair = json.loads(response.text.splitlines()[-1])
    assert attempted[config.DUAL_BASELINE_MODEL] == list(gemini_keys.ordered_keys("baseline"))
    assert pair["baseline"]["unavailable"]
    opt = pair["optimized"]
    assert pair["savings_pct"] is pair["savings_inr"] is opt["savings_pct"] is None
    stages = opt["cost_breakdown_inr"]
    assert len(stages) == 8 and stages["stage_07_llm"] > 0
    assert opt["total_turn_cost_inr"] == round(sum(stages.values()), 8)
    summary = app.ledger(app.a)["dual_summary"]
    assert not summary["comparable"] and summary["net_saved_inr"] is None
    assert summary["optimized_ledger"]["stage_totals"] == stages
    assert summary["optimized_ledger"]["total_cost_inr"] == opt["total_turn_cost_inr"]
