"""Offline policy, routing and API regressions. No network or production database."""
from unittest.mock import patch

import pytest

from backend import engine, main, config
from tests import test_access


@pytest.fixture
def app():
    case = test_access.AccessTests()
    try:
        case.setUp()
        yield case
    finally:
        case.doCleanups()


def dual(case, question):
    return case.query(case.a, question, "dual")


def test_greeting_preserves_pending_and_records_both_modes(app):
    dual(app, "What is my hotel limit?")
    with (patch.object(main, "_ensure_kb_ready", side_effect=AssertionError),
          patch.object(engine, "hybrid_search", side_effect=AssertionError),
          patch.object(app.models, "embed_content", side_effect=AssertionError),
          patch.object(app.models, "generate_content", side_effect=AssertionError)):
        for message in ("Hi!", "hello", "hey", "Thanks!", "bye", "Namaste 🙏"):
            pair = dual(app, message)
            for mode in ("optimized", "baseline"):
                arm = pair[mode]
                assert arm["model_used"] == "greeting"
                assert not any(arm["tokens"].values())
                assert arm["cost_breakdown_inr"]["stage_07_llm"] == 0
                assert arm["cost_breakdown_inr"]["stage_02_embeddings"] == 0
            assert pair["delta_inr"] == pair["savings_pct"] == 0
        rows = app.ledger(app.a)["recent_turns"]
        assert {r["mode"] for r in rows if r["model_used"] == "greeting"} == {"baseline", "optimized"}
        assert pair["optimized"]["state"]["pending_slot"] == "city_tier"
    assert "6,500" in dual(app, "Kolkata")["optimized"]["answer"]
    assert "6,500" in app.query(app.a, "Hello, what is the Mumbai hotel limit?")["answer"]


def test_scope_before_providers(app):
    with (patch.object(app.models, "embed_content", side_effect=AssertionError),
          patch.object(app.models, "generate_content", side_effect=AssertionError)):
        for question in ("Write Python code", "What's the capital of France?", "Tell me a joke",
                         "Give me dating advice", "How are you?", "Who won the World Cup?"):
            pair = dual(app, question)
            for side in ("baseline", "optimized"):
                assert pair[side]["model_used"] == "out_of_scope"
                assert "reimbursement" in pair[side]["answer"]
                assert not pair[side]["citations"]


@pytest.mark.parametrize("claim,approver", [
    ("₹9,000 cross-department claim", "Finance"),
    ("₹25,000 foreign travel and training", "Finance"),
    ("₹25,001 cross-department training", "VP"),
    ("₹26,000 foreign travel and certification", "VP"),
    ("₹20,000 overseas travel", "Manager"),
    ("₹20,001 overseas travel", "Finance"),
])
def test_highest_approval(app, claim, approver):
    reply = app.query(app.a, "Who approves " + claim + "?")
    assert reply["answer"].startswith("**" + approver + " approval")
    assert reply["tokens"]["prompt"] == 0


@pytest.mark.parametrize("phrase,question", [
    ("broadband ₹1,200/month", "3 months broadband"),
    ("Tier-2 cities ₹4,000/night", "2 nights in Jaipur"),
    ("Overseas daily meals ₹3,000/day", "5 din ka London trip meal allowance?"),
    ("International hotel cap ₹12,000/night", "Hotel limit in Dubai?"),
    ("VP approval required above ₹25,000.", "Who approves my ₹29,000 course?"),
])
def test_missing_rules_after_upload(app, phrase, question):
    assert phrase in app.original
    result = app.http.post("/api/policies/upload", headers=app.admin,
                           json={"content": app.original.replace(phrase, "not specified")})
    assert result.status_code == 200
    with patch.object(app.models, "generate_content", side_effect=AssertionError):
        pair = dual(app, question)
        for arm in ("baseline", "optimized"):
            assert pair[arm]["model_used"] == "missing_policy"
            assert "HR/Finance" in pair[arm]["answer"] and "₹" not in pair[arm]["answer"]
            assert pair[arm]["state"]["amount"] is None


def test_adaptive_retrieval_keeps_dual_model_pair(app):
    pair = dual(app, "What is my monthly broadband cap?")
    assert pair["baseline"]["model_used"] == config.DUAL_BASELINE_MODEL
    assert pair["optimized"]["model_used"] == config.DUAL_OPTIMIZED_MODEL
    assert len(pair["optimized"]["citations"]) == 1
    assert pair["optimized"]["tokens"]["prompt"] < pair["baseline"]["tokens"]["prompt"]
    result = dual(app, "Can I claim broadband and gym?")["optimized"]
    assert {c["topic"] for c in result["citations"]} == {"Remote & Home Desk", "Local Transit & Fitness"}
    assert len(result["citations"]) == 2


def test_local_languages(app):
    for q in ("Tier 1 me hotel limit kitna hai?", "मुंबई में होटल की सीमा कितनी है?",
              "কলকাতা হোটেল সীমা কত?", "சென்னை ஹோட்டல் வரம்பு எவ்வளவு?"):
        result = app.query(app.a, q)
        assert "6,500" in result["answer"]
        assert result["state"]["city_tier"] == "Metro"
    result = app.query(app.b, "5 din ka London trip meal allowance?")
    assert "15,000" in result["answer"]
    assert result["state"]["meal_days"] == 5 and result["state"]["nights"] is None
    assert result["state"]["city"] == "London"


def test_cross_department_amount_followups(app):
    q = app.query(app.a, "Who approves my cross-department training claim?")
    assert q["state"]["pending_slot"] == "amount"
    assert "Finance approval" in app.query(app.a, "₹4,000")["answer"]
    assert "VP approval" in app.query(app.a, "Actually make it ₹27,000")["answer"]


def test_comparison_uses_only_executed_services_and_matched_turns(app):
    pair = dual(app, "What is my monthly broadband cap?")
    for side in ("baseline", "optimized"):
        costs = pair[side]["cost_breakdown_inr"]
        assert costs["stage_03_vectordb"] == costs["stage_05_reranking"] == 0
        assert round(sum(costs.values()), 8) == pair[side]["total_turn_cost_inr"]
    ledger = app.ledger(app.a)["dual_summary"]
    assert ledger["comparable"] and ledger["net_saved_inr"] == pair["delta_inr"]
    app.query(app.a, "Kolkata", "optimized")
    app.query(app.a, "What is my broadband cap?", "baseline")
    mixed = app.ledger(app.a)["dual_summary"]
    assert not mixed["comparable"]
    assert mixed["overall_savings_pct"] is None


def recovered_dual(app, question):
    response = app.http.post("/api/chat/dual", headers=app.a, json={
        "session_id": "alice", "query": question, "allow_partial": True, "local_fallback": True,
    })
    assert response.status_code == 200, response.text
    return response.json()


def test_language_switch_with_flash_outage(app):
    dual(app, "What is my hotel limit?")
    dual(app, "Chennai")
    with patch.object(app.models, "generate_content", side_effect=TimeoutError), \
            patch.object(engine, "REASONING_MAX_RETRIES", 0):
        for query, phrase in [("iska cost kya hoga hotel ka", "per night hai"),
                              ("इसका होटल का खर्च कितना होगा?", "प्रति रात")]:
            pair = recovered_dual(app, query)
            for mode in ("baseline", "optimized"):
                arm = pair[mode]
                assert "Chennai" in arm["answer"] and "6,500" in arm["answer"]
                assert phrase in arm["answer"]
                assert arm["tokens"]["prompt"] == arm["cost_breakdown_inr"]["stage_07_llm"] == 0
            assert pair["baseline"]["model_used"] == "local_fallback"
            assert pair["savings_pct"] is pair["delta_inr"] is None
    assert any(r["model_used"] == "local_fallback" for r in app.ledger(app.a)["recent_turns"])


def test_hindi_hotel_subtotal_keeps_meals(app):
    app.query(app.a, "Chennai trip 3 hotel nights and 4 meal days")
    arm = app.query(app.a, "iska cost kya hoga hotel ka")
    assert "19,500" in arm["answer"] and "Kul" in arm["answer"]
    assert arm["state"]["meal_days"] == 4
    arm = app.query(app.a, "२ रात का कितना होगा?")
    assert arm["state"]["nights"] == 2 and "13,000" in arm["answer"]


def test_both_arms_embedding_outage(app):
    with patch.object(app.models, "embed_content", side_effect=RuntimeError("503 UNAVAILABLE")), \
            patch.object(app.models, "generate_content", side_effect=AssertionError):
        pair = recovered_dual(app, "What is the monthly broadband cap?")
    for mode in ("baseline", "optimized"):
        assert pair[mode]["model_used"] == "local_fallback"
        assert "broadband" in pair[mode]["answer"].lower()
    assert pair["savings_pct"] is None


def test_interactive_flash_health_and_recovery(app):
    real = app.models.generate_content
    order = []
    def serve(model, **kwargs):
        order.append(model)
        if len(order) == 1:
            raise RuntimeError("503 UNAVAILABLE")
        return real(model=model, **kwargs)

    with patch.object(engine, "_flash_health", engine.FlashHealth()), \
            patch.object(app.models, "generate_content", side_effect=serve):
        first = recovered_dual(app, "Chennai hotel limit?")
        second = recovered_dual(app, "iska cost kya hoga hotel ka")
        assert first["baseline"]["fallback_triggered"]
        assert second["baseline"]["provider_events"]["backup_first"] == 1
        assert second["baseline"]["routed_model"] == config.DUAL_BACKUP_MODEL
        assert second["savings_pct"] is not None
        assert order == [config.DUAL_BASELINE_MODEL, config.DUAL_BACKUP_MODEL, config.DUAL_BACKUP_MODEL]


def test_backup_has_time_even_after_slow_primary():
    from types import SimpleNamespace
    now = [1000.]
    windows = []
    def generate(client, model, prompt, system, timeout):
        windows.append(timeout)
        if len(windows) == 1:
            now[0] += 6
            raise TimeoutError
        return SimpleNamespace(text="OK")

    health = engine.FlashHealth()
    with patch.object(engine.time, "monotonic", side_effect=lambda: now[0]), \
            patch.object(engine, "_call_generate_with_timeout", side_effect=generate):
        answer = engine._generate_with_retry_and_fallback(
            None, config.DUAL_BASELINE_MODEL, "hotel", "policy",
            standard_backup=True, allow_fallback=False, health=health)
        assert windows == [6000, 10000]
        assert answer[1] == config.DUAL_BACKUP_MODEL
        assert health.backup_first()
        now[0] += 121
        assert not health.backup_first()


def test_dashboard_stream_delivers_once_and_keeps_final_ledger(app):
    import json
    import time
    generate = app.models.generate_content
    def slow_flash(**kwargs):
        time.sleep(.15)
        return generate(**kwargs)
    with patch.object(app.models, "generate_content", side_effect=slow_flash) as calls:
        response = app.http.post("/api/chat/dual", headers=app.a, json={
            "session_id": "alice", "query": "Chennai hotel limit?", "local_fallback": True, "stream": True,
        })
    assert response.status_code == 200
    early, final = map(json.loads, response.text.splitlines())
    assert "6,500" in early["partial"]["answer"]
    assert early["partial"] == final["optimized"]
    assert final["savings_pct"] is not None
    assert len(app.ledger(app.a)["recent_turns"]) == 2
    assert calls.call_count == 1


@pytest.mark.parametrize("word", ["interantional", "internstional", "international", "foregin", "intl"])
def test_kolkata_to_overseas_during_rate_limit(app, word):
    recovered_dual(app, "Hotel limit for Kolkata?")
    with patch.object(app.models, "generate_content", side_effect=RuntimeError("429 RESOURCE_EXHAUSTED")) as calls:
        pair = recovered_dual(app, f"what about {word} ?")
        assert calls.call_count == 2
        assert pair["savings_pct"] is None
        for mode in ("baseline", "optimized"):
            arm = pair[mode]
            assert arm["state"]["active_topic"] == "International Business Travel"
            assert arm["state"]["city_tier"] == "International"
            assert arm["state"]["city"] is arm["state"]["amount"] is None
            assert arm["state"]["pending_slot"] == "city"
            assert "Which overseas city" in arm["answer"]
            assert "Kolkata" not in arm["answer"] and "₹" not in arm["answer"]
            assert [c["topic"] for c in arm["citations"]] == ["International Business Travel"]
        london = recovered_dual(app, "London")
        for mode in ("baseline", "optimized"):
            assert "16,000" in london[mode]["answer"]
            assert london[mode]["state"]["city"] == "London"


def test_overseas_prompt_and_return_to_domestic(app):
    dual(app, "Kolkata hotel limit")
    with patch.object(app.models, "generate_content", wraps=app.models.generate_content) as generate:
        pair = dual(app, "what about interantional?")
        prompt = generate.call_args.kwargs
        assert "Ask which overseas city" in prompt["config"].system_instruction
        assert "[International Business Travel]" in prompt["contents"]
        assert "[Domestic Travel & Stay]" not in prompt["contents"]
        assert pair["baseline"]["state"]["pending_slot"] == "city"
    assert "12,000" in dual(app, "Singapore")["optimized"]["answer"]
    domestic = dual(app, "what about domestic?")["optimized"]
    assert domestic["state"]["pending_slot"] == "city_tier"
    assert domestic["state"]["city"] is None


def test_international_origin_is_not_destination(app):
    app.query(app.a, "Kolkata trip 3 hotel nights 4 meal days")
    abroad = app.query(app.a, "international trip from Kolkata")
    assert abroad["state"]["pending_slot"] == "city"
    assert abroad["state"]["amount"] is None
    assert app.query(app.a, "London")["state"]["amount"] == 60000


@pytest.mark.parametrize("winner", [config.DUAL_BASELINE_MODEL, config.DUAL_BACKUP_MODEL])
def test_first_valid_flash_wins_without_waiting(app, monkeypatch, winner):
    import threading
    started = threading.Event()
    release = threading.Event()
    original = app.models.generate_content
    calls = []

    def generate(model, **kwargs):
        calls.append(model)
        if model == config.DUAL_BACKUP_MODEL:
            started.set()
        if model == winner:
            assert started.wait(1)
        else:
            assert release.wait(3)
        return original(model=model, **kwargs)

    monkeypatch.setattr(engine, "DUAL_HEDGE_MS", 20)
    monkeypatch.setattr(app.models, "generate_content", generate)
    try:
        pair = dual(app, "Mumbai hotel limit?")
        arm = pair["baseline"]
        assert calls == [config.DUAL_BASELINE_MODEL, config.DUAL_BACKUP_MODEL]
        assert arm["model_used"] == winner
        assert arm["provider_events"]["hedges"] == 1
        assert arm["provider_events"]["unconfirmed_hedge_usage"] == 1
        assert pair["savings_pct"] is None
        assert arm["latency_ms"] < 2000
        assert len(app.ledger(app.a)["recent_turns"]) == 2
    finally:
        release.set()


def test_empty_flash_cannot_win(app, monkeypatch):
    from types import SimpleNamespace
    original = app.models.generate_content

    def generate(model, **kwargs):
        if model == config.DUAL_BASELINE_MODEL:
            return SimpleNamespace(text="  ", candidates=[object()])
        return original(model=model, **kwargs)

    monkeypatch.setattr(app.models, "generate_content", generate)
    arm = dual(app, "Hotel in Mumbai")["baseline"]
    assert arm["model_used"] == config.DUAL_BACKUP_MODEL
    assert arm["answer"].strip()
    assert not arm["provider_events"].get("hedges")


@pytest.mark.parametrize("query", [
    "హైదరాబాద్‌లో 3 రాత్రులు హోటల్ బసకు సగటున",
    "హైదరాబాద్లో ౩ రాత్రులు హోటల్ బసకు గరిష్టంగా ఎంత?",
    "హైదరాబాద్‌లో మూడు రాత్రులు హోటల్ బసకు ఎంత?",
])
def test_telugu_hyderabad_stay_after_foreign_question(app, query):
    dual(app, "London 2 nights")
    result = dual(app, query)["optimized"]
    assert result["model_used"] == "python_calculator"
    assert result["state"]["city"] == "Hyderabad" and result["state"]["city_tier"] == "Metro"
    assert result["state"]["amount"] == 19500
    assert result["tokens"]["prompt"] == result["tokens"]["completion"] == 0
    assert len(result["stages"]) == 8
    assert "హైదరాబాద్" in result["answer"] and "మేనేజర్" in result["answer"]
    assert "3 × ₹6,500 = ₹19,500" in result["answer"]
    assert {row["topic"] for row in result["citations"]} == {"Domestic Travel & Stay", "Approvals & Payout"}


def test_telugu_meal_days_and_clarification(app):
    question = dual(app, "హోటల్ పరిమితి ఎంత?")["optimized"]
    assert "ఏ నగరానికి" in question["answer"]
    result = dual(app, "హైదరాబాద్‌లో 3 రాత్రులు హోటల్ 4 రోజులు భోజనం")["optimized"]
    assert "ఫైనాన్స్" in result["answer"] and "₹24,300" in result["answer"]
    assert "4 × ₹1,200" in result["answer"]
    assert "Telugu" in engine.language_hint("బ్రాడ్‌బ్యాండ్ పరిమితి ఎంత?")


def test_standard_flash_uses_one_metered_call_with_secondary():
    from types import SimpleNamespace
    from collections import Counter
    events = Counter()

    def generate(client, model, prompt, system, timeout):
        assert model == config.DUAL_BASELINE_MODEL and 5000 < timeout <= 6000
        return SimpleNamespace(text="OK", usage_metadata=SimpleNamespace(
            prompt_token_count=731, candidates_token_count=25))

    assert config.DUAL_HEDGE_MS >= config.FLASH_ATTEMPT_MS
    with patch.object(engine, "_call_generate_with_timeout", side_effect=generate):
        result = engine._generate_with_retry_and_fallback(
            object(), config.DUAL_BASELINE_MODEL, "hotel", "policy", secondary_client=object(),
            standard_backup=True, allow_fallback=False, health=engine.FlashHealth(), events=events)
    assert result[2:4] == (731, 25)
    assert events["generation_attempts"] == 1 and not events["unconfirmed_hedge_usage"]


def test_flash_36_minimal_thinking_after_gateway_timeout(app):
    original = app.models.generate_content
    def serve(model, **kw):
        if model == config.DUAL_BASELINE_MODEL:
            raise RuntimeError("504 DEADLINE_EXCEEDED")
        assert model == config.DUAL_BACKUP_MODEL
        assert kw["config"].thinking_config.thinking_level == "MINIMAL"
        return original(model=model, **kw)
    with patch.object(app.models, "generate_content", side_effect=serve):
        pair = dual(app, "Mumbai hotel limit?")
    assert pair["baseline"]["model_used"] == config.DUAL_BACKUP_MODEL
    assert pair["savings_pct"] is not None


def test_telugu_terse_followups_stay_local_and_session_scoped(app):
    def ask(q, headers=None):
        return app.query(headers or app.a, q)["answer"]
    with patch.object(app.models, "generate_content", side_effect=AssertionError):
        assert "ఏ నగరానికి" in ask("హోటల్ పరిమితి ఎంత?")
        assert "per night" in ask("Hyderabad hotel limit?", app.b)
        assert "రాత్రికి ₹6,500" in ask("Hyderabad")
        assert "మేనేజర్" in ask("3 nights")
        assert "Total reimbursement" in ask("Change my trip to 2 nights")
        assert "₹13,000" in ask("తెలుగులో చెప్పండి")
        assert "₹19,500" in ask("Hyderabad lo 3 ratrulu hotel limit entha?")


def test_telugu_english_model_repair_priced_on_both_arms(app):
    from types import SimpleNamespace

    def model(**kwargs):
        instruction = kwargs["config"].system_instruction
        assert "Telugu" in instruction
        answer = ("నెలకు ₹1,200 వరకు చెల్లిస్తారు." if instruction.startswith("Translate")
                  else "The monthly cap is ₹1,200.")
        return SimpleNamespace(text=answer, usage_metadata=SimpleNamespace(
            prompt_token_count=100, candidates_token_count=15))

    with patch.object(app.models, "generate_content", side_effect=model):
        pair = dual(app, "నా నెలవారీ బ్రాడ్‌బ్యాండ్ పరిమితి ఎంత?")
    for arm, rates in [(pair["baseline"], (config.BASELINE_INPUT_PER_1M, config.BASELINE_OUTPUT_PER_1M)),
                       (pair["optimized"], (config.FAST_INPUT_PER_1M, config.FAST_OUTPUT_PER_1M))]:
        assert arm["answer"] == "నెలకు ₹1,200 వరకు చెల్లిస్తారు."
        assert arm["provider_events"]["translation_attempts"] == 1
        assert (arm["tokens"]["prompt"], arm["tokens"]["completion"]) == (200, 30)
        assert arm["cost_breakdown_inr"]["stage_07_llm"] == round((200*rates[0]+30*rates[1])/1e6, 8)
        assert len(arm["stages"]) == 8


def test_telugu_outage_messages_and_policy_text(app, monkeypatch):
    monkeypatch.setattr(engine, "REASONING_MAX_RETRIES", 0)
    with patch.object(app.models, "generate_content", side_effect=TimeoutError):
        pair = recovered_dual(app, "నా నెలవారీ బ్రాడ్‌బ్యాండ్ పరిమితి ఎంత?")
    assert "బేస్‌లైన్" in pair["baseline"]["answer"]
    for side in ("optimized", "baseline"):
        answer = pair[side]["answer"]
        assert "బ్రాడ్‌బ్యాండ్‌కు నెలకు ₹1,200" in answer
        assert "Ergonomic" not in answer and "Baseline unavailable" not in answer
    missing = dual(app, "Antarctica hotel limit ఎంత?")["optimized"]
    assert missing["status"] == "policy_missing"
    assert "పాలసీ" in missing["answer"] and "antarctica" in missing["answer"].casefold()


def test_telugu_translation_does_not_change_amounts():
    from types import SimpleNamespace
    from collections import Counter
    events = Counter()
    bad = SimpleNamespace(text="నెలకు ₹12,000.", usage_metadata=SimpleNamespace(
        prompt_token_count=10, candidates_token_count=4))
    with patch.object(engine, "_call_generate_with_timeout", return_value=bad):
        answer, inputs, outputs = engine._regional_generation(
            "Your limit is ₹1,200.", config.DUAL_OPTIMIZED_MODEL, None, events, 55, 7, "Telugu")
    assert "₹1,200" in answer and "₹12,000" not in answer
    assert events["translation_unavailable"] == 1 and (inputs, outputs) == (65, 11)


@pytest.mark.parametrize("question, city, phrase", [
    ("ಬೆಂಗಳೂರಿನಲ್ಲಿ ೩ ರಾತ್ರಿ ಹೋಟೆಲ್ ಮತ್ತು ೪ ದಿನ ಊಟದ ಮಿತಿ ಎಷ್ಟು?", "Bengaluru", "ಹಣಕಾಸು"),
    ("हैदराबाद में ३ रातें होटल और ४ दिन खाना कितना मिलेगा?", "Hyderabad", "वित्त विभाग"),
])
def test_regional_stay_and_finance(app, question, city, phrase):
    arm = app.query(app.a, question)
    assert arm["state"]["city"] == city
    assert arm["state"]["amount"] == 24300
    assert phrase in arm["answer"] and "₹24,300" in arm["answer"]
    assert "Eligible meals" not in arm["answer"] and "approval" not in arm["answer"]
    assert arm["tokens"]["prompt"] == 0


def test_kannada_followups_and_explicit_hindi_switch(app):
    ask = lambda q: app.query(app.a, q)["answer"]
    assert "ನಗರ" in ask("ಹೋಟೆಲ್ ಮಿತಿ ಎಷ್ಟು?")
    assert "ರಾತ್ರಿಗೆ" in ask("Bengaluru")
    assert "₹19,500" in ask("3 nights")
    hindi = ask("कृपया हिंदी में बताओ")
    assert "मैनेजर" in hindi and "₹19,500" in hindi
    assert "₹13,000" in ask("2 nights")
    assert "ವ್ಯವಸ್ಥಾಪಕರ" in ask("ಕನ್ನಡದಲ್ಲಿ ಹೇಳಿ")
    assert "Total reimbursement" in ask("Change the stay to 4 nights")


@pytest.mark.parametrize("question,phrase", [
    ("ತಿಂಗಳಿಗೆ ಬ್ರಾಡ್‌ಬ್ಯಾಂಡ್ ಮಿತಿ ಎಷ್ಟು?", "ತಿಂಗಳಿಗೆ"),
    ("ब्रॉडबैंड की मासिक सीमा कितनी है?", "प्रति माह"),
])
def test_hindi_kannada_dual_outage(app, monkeypatch, question, phrase):
    monkeypatch.setattr(engine, "REASONING_MAX_RETRIES", 0)
    with patch.object(app.models, "generate_content", side_effect=TimeoutError):
        pair = recovered_dual(app, question)
    for arm in ("baseline", "optimized"):
        text = pair[arm]["answer"]
        assert "₹1,200" in text and phrase in text
        assert not any(word in text for word in ("Baseline unavailable", "Ergonomic", "Estimate only"))


@pytest.mark.parametrize("query,phrase", [
    ("Bengaluru alli 3 nights hotel eshtu?", "ಮರುಪಾವತಿ"),
    ("Mumbai hotel 3 nights reply in Hindi", "मैनेजर"),
])
def test_requested_script_for_roman_input(app, query, phrase):
    answer = app.query(app.a, query)["answer"]
    assert phrase in answer and "₹19,500" in answer
