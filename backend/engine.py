"""RECKON query engine with persistent conversation state and policy-based calculations."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import hashlib
import json
import math
import random
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

try:
    from backend.config import (
        BASELINE_COHERE_RERANK_PER_SEARCH,
        BASELINE_EMBED_PER_1M,
        BASELINE_INPUT_PER_1M,
        BASELINE_MODEL,
        BASELINE_OUTPUT_PER_1M,
        BASELINE_PINECONE_PER_QUERY,
        BASELINE_TOP_K,
        CACHE_SIMILARITY_THRESHOLD,
        DB_PATH,
        FAST_INPUT_PER_1M,
        FAST_OUTPUT_PER_1M,
        INFRA_PER_TURN,
        LITE_MODEL,
        LLM_BASE_DELAY_SEC,
        LLM_JITTER_MAX_SEC,
        LLM_MAX_RETRIES,
        LLM_TIMEOUT_MS,
        METRO_CITIES,
        OPTIMIZED_EMBED_PER_1M,
        OPTIMIZED_FAST_TOP_K,
        OPTIMIZED_REASONING_TOP_K,
        REASONING_INPUT_PER_1M,
        REASONING_MAX_RETRIES,
        REASONING_OUTPUT_PER_1M,
        STRONG_MODEL,
        TIER2_CITIES,
    )
    from backend.ingest import (
        embed_text,
        get_connection,
        get_genai_client,
        get_secondary_genai_client,
        init_db,
    )
    from backend.retrieval import hybrid_search
except ImportError:
    from config import (
        BASELINE_COHERE_RERANK_PER_SEARCH,
        BASELINE_EMBED_PER_1M,
        BASELINE_INPUT_PER_1M,
        BASELINE_MODEL,
        BASELINE_OUTPUT_PER_1M,
        BASELINE_PINECONE_PER_QUERY,
        BASELINE_TOP_K,
        CACHE_SIMILARITY_THRESHOLD,
        DB_PATH,
        FAST_INPUT_PER_1M,
        FAST_OUTPUT_PER_1M,
        INFRA_PER_TURN,
        LITE_MODEL,
        LLM_BASE_DELAY_SEC,
        LLM_JITTER_MAX_SEC,
        LLM_MAX_RETRIES,
        LLM_TIMEOUT_MS,
        METRO_CITIES,
        OPTIMIZED_EMBED_PER_1M,
        OPTIMIZED_FAST_TOP_K,
        OPTIMIZED_REASONING_TOP_K,
        REASONING_INPUT_PER_1M,
        REASONING_MAX_RETRIES,
        REASONING_OUTPUT_PER_1M,
        STRONG_MODEL,
        TIER2_CITIES,
    )
    from ingest import (
        embed_text,
        get_connection,
        get_genai_client,
        get_secondary_genai_client,
        init_db,
    )
    from retrieval import hybrid_search

_DOMAIN_PATTERNS: dict[str, tuple[str, ...]] = {
    "travel": ("travel", "hotel", "stay", "metro", "tier-2", "tier 2", "meal", "meals", "alcohol", "night", "bengaluru", "mumbai", "delhi"),
    "desk": ("desk", "ergonomic", "chair", "monitor", "home", "remote", "broadband", "internet", "wifi", "24 months"),
    "upskilling": ("upskill", "learning", "course", "exam", "certification", "cert", "vp", "passing"),
    "transit_fitness": ("commute", "transit", "pass", "metro pass", "bus", "fitness", "wellness", "gym", "carry-forward"),
    "approvals": ("approve", "approves", "approval", "auto-approved", "manager", "finance", "payout", "settlement", "sla", "payroll"),
}

_NEGATION_WORDS = frozenset(
    {
        "no",
        "not",
        "never",
        "without",
        "exclude",
        "excluded",
        "excluding",
        "except",
        "non",
        "cant",
        "can't",
        "cannot",
        "dont",
        "don't",
        "doesnt",
        "doesn't",
        "isnt",
        "isn't",
        "wont",
        "won't",
    }
)


def init_engine_tables(conn: sqlite3.Connection) -> None:
    """Create session_state, semantic_cache, chat_history, and cost_ledger tables."""
    init_db(conn)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS session_state (
            session_id TEXT PRIMARY KEY,
            active_topic TEXT,
            intent TEXT,
            city_tier TEXT,
            city TEXT,
            nights INTEGER,
            meal_days INTEGER,
            amount REAL,
            pending_slot TEXT,
            policy_version TEXT,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS semantic_cache (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            active_topic TEXT NOT NULL DEFAULT '',
            query_text TEXT NOT NULL,
            query_embedding BLOB NOT NULL,
            signature TEXT,
            answer TEXT NOT NULL,
            policy_hashes_json TEXT NOT NULL,
            sources_json TEXT NOT NULL,
            model_used TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chat_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS cost_ledger (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            mode TEXT NOT NULL,
            query_text TEXT NOT NULL,
            model_used TEXT NOT NULL,
            cache_hit INTEGER NOT NULL,
            prompt_tokens INTEGER NOT NULL,
            completion_tokens INTEGER NOT NULL,
            embed_tokens INTEGER NOT NULL,
            stage_01_ingestion REAL NOT NULL,
            stage_02_embeddings REAL NOT NULL,
            stage_03_vectordb REAL NOT NULL,
            stage_04_retrieval REAL NOT NULL,
            stage_05_reranking REAL NOT NULL,
            stage_06_context REAL NOT NULL,
            stage_07_llm REAL NOT NULL,
            stage_08_infra REAL NOT NULL,
            total_cost_inr REAL NOT NULL,
            baseline_equivalent_cost_inr REAL NOT NULL,
            savings_pct REAL NOT NULL,
            latency_ms REAL NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.commit()
    _migrate_state(conn)
    conn.execute("CREATE INDEX IF NOT EXISTS cache_context ON semantic_cache(active_topic, signature)")


def _estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4)) if text else 0


def _is_quota_429_error(exc: Exception) -> bool:
    """Return True specifically for HTTP 429 / RESOURCE_EXHAUSTED quota errors."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code == 429:
        return True
    status = str(getattr(exc, "status", "")).upper()
    msg = str(exc).upper()
    return "429" in msg or "RESOURCE_EXHAUSTED" in status or "RESOURCE_EXHAUSTED" in msg or "RATE LIMIT" in msg


def _is_retryable_genai_error(exc: Exception) -> bool:
    """Return True for HTTP 429, 503 (UNAVAILABLE), 504 (DEADLINE_EXCEEDED), or timeouts."""
    if isinstance(exc, TimeoutError) or _is_quota_429_error(exc):
        return True
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code in (503, 504):
        return True
    if isinstance(exc, (genai_errors.ServerError, genai_errors.APIError)):
        status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        if status_code in (503, 504):
            return True
    status = str(getattr(exc, "status", "")).upper()
    msg = str(exc).upper()
    return (
        "503" in msg
        or "504" in msg
        or "UNAVAILABLE" in status
        or "UNAVAILABLE" in msg
        or "HIGH DEMAND" in msg
        or "DEADLINE_EXCEEDED" in status
        or "DEADLINE_EXCEEDED" in msg
        or "TIMED OUT" in msg
        or "TIMEOUT" in msg
    )


def _call_generate_with_timeout(
    client: genai.Client,
    target_model: str,
    prompt: str,
    system_instruction: str,
    timeout_ms: int,
) -> Any:
    """Enforce exact client-side timeout while respecting Gemini's >=10s server deadline floor."""
    server_timeout_ms = max(10000, timeout_ms)
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(
        client.models.generate_content,
        model=target_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.1,
            http_options=types.HttpOptions(timeout=server_timeout_ms),
        ),
    )
    try:
        return future.result(timeout=timeout_ms / 1000.0)
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def _generate_with_retry_and_fallback(
    client: genai.Client,
    model: str,
    prompt: str,
    system_instruction: str,
    max_retries: int = LLM_MAX_RETRIES,
    base_delay: float = LLM_BASE_DELAY_SEC,
    allow_fallback: bool = True,
    sleep_fn: Callable[[float], None] = time.sleep,
    secondary_client: genai.Client | None = None,
) -> tuple[str, str, int, int, bool]:
    """Call Gemini with secondary-key 429 retry, backoff on 503/504, and LITE_MODEL fallback."""
    models_to_try = [model]
    if allow_fallback and model != LITE_MODEL:
        models_to_try.append(LITE_MODEL)

    last_exc: Exception | None = None
    fallback_triggered = False

    for idx, target_model in enumerate(models_to_try):
        if idx > 0:
            fallback_triggered = True
        model_retries = (
            min(max_retries, REASONING_MAX_RETRIES)
            if target_model == STRONG_MODEL
            else max_retries
        )
        clients_to_try = [client]
        if secondary_client is not None:
            clients_to_try.append(secondary_client)

        for active_client in clients_to_try:
            switched_to_secondary = False
            for attempt in range(model_retries + 1):
                try:
                    response = _call_generate_with_timeout(
                        active_client,
                        target_model,
                        prompt,
                        system_instruction,
                        LLM_TIMEOUT_MS,
                    )
                    text = (getattr(response, "text", None) or "").strip()
                    usage = getattr(response, "usage_metadata", None)
                    prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
                    completion_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
                    if prompt_tokens == 0:
                        prompt_tokens = _estimate_tokens(system_instruction + "\n" + prompt)
                    if completion_tokens == 0:
                        completion_tokens = _estimate_tokens(text)
                    return text, target_model, prompt_tokens, completion_tokens, fallback_triggered
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    if (
                        _is_quota_429_error(exc)
                        and secondary_client is not None
                        and active_client is client
                    ):
                        switched_to_secondary = True
                        break
                    if _is_retryable_genai_error(exc):
                        if attempt < model_retries:
                            jitter = random.uniform(0.0, LLM_JITTER_MAX_SEC)
                            sleep_fn(round(base_delay * (2**attempt) + jitter, 3))
                            continue
                        break
                    raise
            if not switched_to_secondary:
                break

    assert last_exc is not None
    raise last_exc


_STATE_COLUMNS = {
    "active_topic": "TEXT", "intent": "TEXT", "city_tier": "TEXT", "city": "TEXT",
    "nights": "INTEGER", "meal_days": "INTEGER", "amount": "REAL",
    "pending_slot": "TEXT", "policy_version": "TEXT",
}
_TRAVEL = "Domestic Travel & Stay"
_APPROVALS = "Approvals & Payout"
_TRAVEL_INTENTS = {"hotel_limit", "hotel_total", "meal_limit", "calculate_trip_limit"}
_QUESTIONS = {
    "city_tier": "Which city are you travelling to? You can also say Metro or Tier-2.",
    "nights": "How many nights will you stay at the hotel?",
    "meal_days": "How many days of eligible meals should I include? Say 0 for no meals.",
    "amount": "What is the claim amount in rupees?",
}


def _migrate_state(conn: sqlite3.Connection) -> None:
    """Add nullable columns without losing existing sessions or trusting old cache entries."""
    tables = {"session_state": _STATE_COLUMNS, "semantic_cache": {"signature": "TEXT"}}

    def missing():
        for table, columns in tables.items():
            existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
            for name, kind in columns.items():
                if name not in existing:
                    yield table, name, kind

    if next(missing(), None) is not None:
        # Another worker can finish the migration between the first check and this lock.
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            for table, name, kind in missing():
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {kind}")


_DB_WRITE_LOCK = threading.Lock()


def _ensure_tables(db_path: Path) -> None:
    with _DB_WRITE_LOCK, contextlib.closing(get_connection(db_path)) as conn, conn:
        init_engine_tables(conn)


def _read_session_state(conn: sqlite3.Connection, session_id: str) -> dict[str, Any]:
    row = conn.execute("SELECT * FROM session_state WHERE session_id = ?", (session_id,)).fetchone()
    values = dict(row) if row else {}
    return {key: values.get(key) for key in _STATE_COLUMNS}


def get_session_state(session_id: str, db_path: Path = DB_PATH) -> dict[str, Any]:
    """Read new and legacy sessions without creating a database on a read."""
    if db_path.exists():
        with contextlib.closing(get_connection(db_path)) as conn:
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='session_state'").fetchone():
                return _read_session_state(conn, session_id)
    return dict.fromkeys(_STATE_COLUMNS)


def _save_session_state(conn: sqlite3.Connection, session_id: str, state: dict[str, Any]) -> None:
    columns = ", ".join(_STATE_COLUMNS)
    parameters = ", ".join(f":{key}" for key in _STATE_COLUMNS)
    assignments = ", ".join(f"{key}=excluded.{key}" for key in _STATE_COLUMNS)
    conn.execute(
        f"""INSERT INTO session_state (session_id, {columns})
            VALUES (:session_id, {parameters})
            ON CONFLICT(session_id) DO UPDATE SET {assignments}, updated_at=CURRENT_TIMESTAMP""",
        {"session_id": session_id, **{key: state.get(key) for key in _STATE_COLUMNS}},
    )


def _policy_version(hashes: dict[str, str]) -> str:
    snapshot = json.dumps(hashes, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(snapshot.encode()).hexdigest()


def _extract_cache_signature(query: str, state: dict[str, Any]) -> str:
    """Persist the resolved context at insertion time. A bare follow-up cannot reconstruct it."""
    normalized = re.sub(r"(?<=\d),(?=\d)", "", query.lower())
    words = set(re.findall(r"[a-z']+", normalized))
    fields = {key: state.get(key) for key in _STATE_COLUMNS}
    if fields["amount"] is not None:
        # SQLite returns REAL, while a newly calculated whole-rupee sum is an int.
        fields["amount"] = str(fields["amount"]).removesuffix(".0")
    return json.dumps({
        "state": fields,
        "numbers": re.findall(r"\d+(?:\.\d+)?", normalized),
        "negations": sorted(words & _NEGATION_WORDS),
    }, sort_keys=True, separators=(",", ":"), allow_nan=False)


_NUMBERS = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen twenty"
).split()
_COUNT = r"(?:\d{1,4}|" + "|".join(_NUMBERS) + r")"
_TIER2 = r"\btier[\s‐‑–-]?(?:2|two|ii)\b"
_CITIES = {city: "Metro" for city in METRO_CITIES} | {city: "Tier-2" for city in TIER2_CITIES}
_CITY_PATTERN = re.compile(r"\b(?:" + "|".join(map(re.escape, sorted(_CITIES, key=len, reverse=True))) + r")\b")
_MONEY = re.compile(r"(?:₹|\brs\.?|\binr)\s*(\d[\d,]*(?:\.\d{1,2})?)(?!\d|\.\d)")
_PLAIN_AMOUNT = re.compile(r"(?<![\w.-])\d[\d,]*(?:\.\d{1,2})?(?!\w|\.\d)")


def _location(text: str) -> tuple[str | None, str | None]:
    text = re.sub(r"\bnot\s+(?:metro|tier[\s-]?2)\b", "", text)
    match = _CITY_PATTERN.search(text)
    city = match.group() if match else None
    if re.search(_TIER2, text):
        tier = "Tier-2"
    elif re.search(r"\bmetro\b(?!\s+pass)", text):
        tier = "Metro"
    else:
        tier = _CITIES.get(city)
    if not city or _CITIES[city] != tier:
        return None, tier
    return {"bangalore": "Bengaluru", "ncr": "NCR"}.get(city, city.title()), tier


def _extract_amount(text: str, *, allow_small: bool = False) -> float | None:
    money = _MONEY.search(text)
    if money:
        token = money[1]
    else:
        cleaned = re.sub(r"\b\d+\s+(?:(?:hotel|meal) )?(?:days?|nights?)\b", "", text)
        token = _PLAIN_AMOUNT.search(re.sub(_TIER2, "", cleaned))
        if not token:
            return None
        token = token.group()
    clean = token.replace(",", "")
    if len(clean) > 15:
        return None
    value = float(clean)
    return value if money or allow_small or value >= 100 else None


def _count(text: str, suffix: str = "") -> int | None:
    pattern = rf"(?<![\w.₹-])({_COUNT})(?:\s+|-){suffix}\b" if suffix else rf"({_COUNT})"
    match = re.search(pattern, text) if suffix else re.fullmatch(pattern, text.strip(" .!?"))
    if not match:
        return None
    return int(match[1]) if match[1].isdigit() else _NUMBERS.index(match[1])


def _required_slot(state: dict[str, Any]) -> str | None:
    required = {
        "hotel_limit": ("city_tier",),
        "hotel_total": ("city_tier", "nights"),
        "calculate_trip_limit": ("city_tier", "nights", "meal_days"),
        "claim_approval": ("amount",),
        "commute_bill": ("amount",),
        "learning_vp": ("amount",),
    }
    return next((k for k in required.get(state["intent"], ()) if state[k] is None), None)


def _resolve_turn(prev: dict[str, Any], query: str, version: str) -> dict[str, Any]:
    """Use explicit intent first, then merge a reply only into its current thread."""
    text = query.casefold()
    if re.search(r"\b(?:new (?:trip|(?:travel )?claim|question)|separate question|start over|forget (?:that|the trip))\b", text):
        prev = {}
    old = prev.get("intent")
    pending = prev.get("pending_slot")
    city, tier = _location(text)
    nights = _count(text, r"(?:hotel )?nights?")
    days = _count(text, r"(?:(?:eligible )?meal )?days?")
    if re.search(r"\b(?:no|without) meals?\b", text):
        days = 0
    if pending == "nights" and nights is None:
        nights = _count(text)
    if pending == "meal_days" and days is None:
        days = _count(text)
    hotel = bool(re.search(r"\b(?:hotels?|lodging|stay|nightly|nights?|accommodation)\b", text))
    meals = bool(re.search(r"\b(?:meals?|food)\b", text))
    total = bool(re.search(r"\b(?:total|combined|budget|calculate|altogether|entire|whole)\b", text))
    approval = bool(re.search(r"\b(?:approv(?:e|es|al|er)|signs? off|reviews?)\b", text))
    amount = _extract_amount(text, allow_small=approval or pending == "amount" or old in {
        "claim_approval", "commute_bill", "learning_vp"
    })
    state = dict.fromkeys(_STATE_COLUMNS)
    state.update(policy_version=version, amount=amount)

    # A new subject cancels a pending question. Keep distinct intents even within one section.
    for pattern, topic, intent in (
        (r"broadband|internet|wi-?fi", "Remote & Home Desk", "broadband"),
        (r"desk|chair|ergonomic|monitor", "Remote & Home Desk", "desk"),
        (r"course|learning|upskill\w*|exam|certification|vp", "Upskilling & Exams", "learning"),
        (r"commut\w*|transit|metro pass", "Local Transit & Fitness", "commute"),
        (r"fitness|wellness|gym", "Local Transit & Fitness", "fitness"),
        (r"payout|settlement|payroll|sla", _APPROVALS, "payout"),
    ):
        if re.search(rf"\b(?:{pattern})\b", text):
            if intent == "commute" and "bill" in text and amount is not None and "single" in text:
                intent = "commute_bill"
            if intent == "learning" and "vp" in text and amount is not None:
                intent = "learning_vp"
            state.update(active_topic=topic, intent=intent)
            return state

    if old in {"commute_bill", "learning_vp"} and amount is not None and not (hotel or meals or approval):
        state.update(active_topic=prev["active_topic"], intent=old)
        return state
    travel = old in _TRAVEL_INTENTS or (old is None and prev.get("active_topic") == _TRAVEL)
    correction = bool(re.search(r"\b(?:actually|instead|change|make|meant|sorry|what about|what if)\b", text))
    trip = bool(re.search(r"\btrip\b", text)) and (total or "how much" in text)
    followup = bool(re.search(r"\b(?:that|it|this|those|what about|and|what if)\b", text))
    if approval and not (hotel or meals or nights is not None or trip or (travel and total)):
        if amount is None and travel and prev.get("amount") is not None:
            # Keep the trip editable after "Who approves it?".
            state.update(prev, policy_version=version)
        elif not re.search(r"\b(?:bands|tiers|rules|thresholds|levels|process|compare)\b", text):
            state.update(active_topic=_APPROVALS, intent="claim_approval")
    elif old == "claim_approval" and (amount is not None or pending) and not (hotel or meals or tier):
        state.update(active_topic=_APPROVALS, intent=old)
    elif re.search(r"\b(?:gst|tax(?:es)?|receipt\w*|international|alcohol|refund|installation|documents?|documentation)\b", text):
        if travel and followup:
            state.update(prev, pending_slot=None, policy_version=version)
        state.update(intent="policy_question")
        if hotel or meals:
            state.update(active_topic=_TRAVEL, nights=nights, meal_days=days)
        if tier:
            state.update(city=city, city_tier=tier)
    elif (hotel or tier or pending == "city_tier") and (
        re.search(r"\b(?:compare|versus|vs|both tiers|show both)\b", text)
        or (re.search(_TIER2, text) and "metro" in text and "not" not in text)
    ):
        state.update(active_topic=_TRAVEL, intent="compare_tiers")
    elif _MONEY.search(text) and (hotel or meals or travel):
        # Explicit expenses are not the same thing as a maximum allowance.
        state.update(intent="expense_question", active_topic=_TRAVEL, city=city if tier else prev.get("city"),
                     city_tier=tier or prev.get("city_tier"), nights=nights, meal_days=days)
    elif (hotel or meals or nights is not None or trip
          or (travel and (tier or pending or days is not None or total or correction))):
        if travel:
            state.update(prev, amount=None, policy_version=version)
        if tier:
            state.update(city=city, city_tier=tier)
        elif travel and re.search(r"\b(?:destination|city|hotel in|stay in|travelling to)\b", text):
            # Never price an unrecognized new destination with the previous city's rate.
            state.update(city=None, city_tier=None)
        if nights is not None:
            state["nights"] = nights or None
        if days is not None:
            state["meal_days"] = days
        if (trip and not hotel) or (meals and (hotel or nights is not None)) or (
            days is not None and (hotel or state["nights"] is not None)
        ):
            intent = "calculate_trip_limit"
        elif hotel and re.search(r"\b(?:per night|nightly|hotel limit|hotel cap)\b", text) and nights is None:
            intent = "hotel_limit"
            state.update(nights=None, meal_days=None)
        elif old == "calculate_trip_limit" and (pending or correction or tier or nights is not None or days is not None or total):
            intent = old
        elif meals or days is not None:
            intent = "meal_limit"
            if days is None:
                state["meal_days"] = None
        elif hotel or nights is not None:
            intent = "hotel_total" if nights is not None or total or "for my stay" in text else "hotel_limit"
            if intent == "hotel_limit":
                state.update(nights=None, meal_days=None)
        else:
            intent = old or "hotel_limit"
        state.update(active_topic=_TRAVEL, intent=intent)
    elif amount is not None and old in {"commute", "learning", "desk", "broadband", "fitness"}:
        state.update(active_topic=prev["active_topic"], intent=old)
    elif followup and old and not travel:
        state.update(prev, pending_slot=None, policy_version=version, intent="policy_question")
    else:
        state.update(intent="policy_question", city=city, city_tier=tier)
    state["pending_slot"] = _required_slot(state)
    return state


def _section(conn: sqlite3.Connection, topic: str) -> dict[str, Any]:
    # Exact section retrieval is sufficient for a known rule, even on a city-only reply.
    rows = conn.execute(
        "SELECT section_id, topic, content FROM chunks WHERE topic = ?", (topic,)
    ).fetchall()
    if len(rows) != 1:
        raise ValueError(f"Missing or ambiguous policy section: {topic}")
    return {**dict(rows[0]), "score": 1.0}


def _rule_value(section: dict[str, Any], pattern: str) -> int:
    """Read a unique whole-rupee limit from the indexed policy, with no guessed defaults."""
    matches = re.findall(pattern, section["content"], re.I)
    if len(matches) != 1:
        raise ValueError("Cannot verify the current policy rule")
    return int(matches[0].replace(",", ""))


def _approval_level(amount: float, section: dict[str, Any]) -> str:
    low = _rule_value(section, r"below ₹([\d,]+) auto-approved")
    high = _rule_value(section, r"above ₹([\d,]+) Finance approval")
    if low > high or not re.search(
        rf"₹{low} to ₹{high} Manager approval", section["content"].replace(",", ""), re.I
    ):
        raise ValueError("Inconsistent approval bands")
    if amount < low:
        return "Automatic approval"
    return "Manager approval" if amount <= high else "Finance approval"


def _calculate_trip(
    nights: int, meal_days: int, nightly_cap: int, daily_cap: int, approvals: dict[str, Any]
) -> tuple[int, int, int, str]:
    """Phase 1 calculation. Nights and eligible meal days are independent quantities."""
    hotel = nights * nightly_cap
    meals = meal_days * daily_cap
    total = hotel + meals
    return hotel, meals, total, _approval_level(total, approvals)


def _local_answer(
    conn: sqlite3.Connection, state: dict[str, Any]
) -> tuple[str, list[dict[str, Any]]]:
    """Render a single decision from the current indexed policy and update the total."""
    intent = state["intent"]
    if intent in {"commute_bill", "learning_vp"}:
        section = _section(conn, state["active_topic"])
        if intent == "commute_bill":
            minimum = _rule_value(section, r"single bill above ₹([\d,]+)\)")
            result = "meets" if state["amount"] > minimum else "does not meet"
            return f"Your bill {result} the single-bill requirement of more than ₹{minimum:,}.", [section]
        threshold = _rule_value(section, r"VP approval required above ₹([\d,]+)\.")
        result = "required" if state["amount"] > threshold else "not required"
        return f"VP approval is {result}. The threshold is above ₹{threshold:,}.", [section]
    if intent == "claim_approval":
        approvals = _section(conn, _APPROVALS)
        amount = state["amount"]
        label = f"{amount:,.2f}".removesuffix(".00")
        return f"**{_approval_level(amount, approvals)} applies to ₹{label}.**", [approvals]

    travel = _section(conn, _TRAVEL)
    tier = state["city_tier"]
    if intent == "meal_limit":
        daily = _rule_value(travel, r"daily meals ₹([\d,]+)/day")
        days = state["meal_days"]
        extra = " Alcohol is excluded." if "alcohol strictly excluded" in travel["content"].lower() else ""
        if days is None:
            return f"**Eligible meals are capped at ₹{daily:,}/day.**{extra}", [travel]
        state["amount"] = days * daily
        unit = "day" if days == 1 else "days"
        return f"**Meal limit for {days} {unit} is ₹{state['amount']:,}.**{extra}", [travel]

    rates = {
        "Metro": r"Metro cities [^;]*?hotel cap ₹([\d,]+)/night",
        "Tier-2": r"Tier-2 cities ₹([\d,]+)/night",
    }
    if intent == "compare_tiers":
        metro, tier2 = (_rule_value(travel, p) for p in rates.values())
        return f"**Nightly hotel caps**\n- Metro ₹{metro:,}\n- Tier-2 ₹{tier2:,}", [travel]
    nightly = _rule_value(travel, rates[tier])
    if intent == "hotel_limit":
        return f"**Your {tier} hotel limit is ₹{nightly:,} per night.**", [travel]

    nights = state["nights"]
    days = state["meal_days"] if intent == "calculate_trip_limit" else 0
    daily = _rule_value(travel, r"daily meals ₹([\d,]+)/day") if days else 0
    approvals = _section(conn, _APPROVALS)
    hotel, meals, total, approval = _calculate_trip(nights, days, nightly, daily, approvals)
    state["amount"] = total
    answer = (
        f"**Maximum claim ₹{total:,}. {approval} applies at this amount.**\n"
        f"- {tier} hotel — {nights} × ₹{nightly:,} = ₹{hotel:,}"
    )
    if days:
        answer += f"\n- Eligible meals — {days} × ₹{daily:,} = ₹{meals:,}"
    return answer, [travel, approvals]


def classify_query_complexity(query: str) -> tuple[str, int, str]:
    """Route single-rule lookups to LITE_MODEL and multi-step/multi-domain queries to STRONG_MODEL."""
    lower = query.lower()
    words = lower.split()
    matched_domains = [
        domain
        for domain, keywords in _DOMAIN_PATTERNS.items()
        if any(kw in lower for kw in keywords)
    ]
    has_calc_kw = bool(
        re.search(
            r"\b(\d+\s*(nights?|days?|months?|x|\*)|total|nights?|days?|plus|combined|sum|calculate|how much altogether|altogether|gst|tax)\b",
            lower,
        )
        or "%" in lower
        or len(re.findall(r"(?:₹|rs\.?|inr)\s*[\d,]+", lower)) >= 2
    )
    has_second_condition = bool(
        re.search(r"\b(and|plus|who approves|approves|approval|exceed|limit|meals?)\b", lower)
    )
    has_multi_clause_long = len(words) > 12 and bool(
        re.search(r"\b(and|plus|if|whether|both|while)\b|[,;?]", lower)
    )
    has_multi_constraint = bool(
        re.search(r"\b(and also|both|combine|within|whether|exceed|remaining|split)\b", lower)
        or lower.count("?") >= 2
        or (" if " in f" {lower} " and len(words) > 6)
    )

    reasons: list[str] = []
    if len(matched_domains) >= 2:
        reasons.append(f"multi_domain({','.join(matched_domains)})")
    if has_calc_kw and (has_second_condition or re.search(r"\b\d+\s*(nights?|days?|months?)\b", lower) or "gst" in lower or "tax" in lower or "%" in lower):
        reasons.append("multi_step_arithmetic")
    if has_multi_constraint or has_multi_clause_long:
        reasons.append("multiple_constraints")

    if reasons:
        return STRONG_MODEL, OPTIMIZED_REASONING_TOP_K, "; ".join(reasons)
    return LITE_MODEL, OPTIMIZED_FAST_TOP_K, "single_rule_lookup"


def _load_current_policy_hashes(conn: sqlite3.Connection) -> dict[str, str]:
    return {
        row["section_id"]: row["sha256_hash"]
        for row in conn.execute("SELECT section_id, sha256_hash FROM chunks")
    }


def _lookup_semantic_cache(
    conn: sqlite3.Connection,
    gate_topic: str,
    query_text: str,
    query_vec: np.ndarray | None,
    current_hashes: dict[str, str],
    signature: str,
) -> tuple[dict[str, Any] | None, list[int]]:
    """Filter cache by active_topic, cosine >= threshold, numeric/negation guard, and SHA-256 validity."""
    rows = conn.execute(
        """
        SELECT id, active_topic, query_text, query_embedding, answer,
               policy_hashes_json, sources_json, model_used
        FROM semantic_cache
        WHERE active_topic = ? AND signature = ?
        """,
        (gate_topic, signature),
    ).fetchall()

    best_match: dict[str, Any] | None = None
    best_sim = -1.0
    stale_ids: list[int] = []

    for row in rows:
        if query_vec is None:
            if row["query_embedding"] or row["query_text"] != query_text:
                continue
            sim = 1.0
        else:
            cached_vec = np.frombuffer(row["query_embedding"], dtype=np.float32)
            if cached_vec.shape != query_vec.shape:
                continue
            sim = float(np.dot(cached_vec, query_vec))
            if sim < CACHE_SIMILARITY_THRESHOLD:
                continue

        expected_hashes: dict[str, str] = json.loads(row["policy_hashes_json"])
        if not expected_hashes or any(
            current_hashes.get(sec_id) != expected_hash
            for sec_id, expected_hash in expected_hashes.items()
        ):
            stale_ids.append(int(row["id"]))
            continue

        if sim > best_sim:
            best_sim = sim
            best_match = {
                "answer": row["answer"],
                "sources": json.loads(row["sources_json"]),
                "model_used": row["model_used"],
                "similarity_score": round(sim, 6),
                "matched_query": row["query_text"],
            }

    return best_match, stale_ids


def _calculate_stage_costs(
    *,
    mode: str,
    model_used: str,
    cache_hit: bool,
    prompt_tokens: int,
    completion_tokens: int,
    embed_tokens: int,
    baseline_prompt_tokens: int,
    baseline_completion_tokens: int,
) -> dict[str, float]:
    baseline_equiv = round(
        0.0
        + (embed_tokens * BASELINE_EMBED_PER_1M / 1_000_000)
        + BASELINE_PINECONE_PER_QUERY
        + 0.0
        + BASELINE_COHERE_RERANK_PER_SEARCH
        + 0.0
        + (
            baseline_prompt_tokens * BASELINE_INPUT_PER_1M
            + baseline_completion_tokens * BASELINE_OUTPUT_PER_1M
        )
        / 1_000_000
        + INFRA_PER_TURN,
        8,
    )

    if mode == "baseline":
        stages = {
            "stage_01_ingestion": 0.0,
            "stage_02_embeddings": round(embed_tokens * BASELINE_EMBED_PER_1M / 1_000_000, 8),
            "stage_03_vectordb": BASELINE_PINECONE_PER_QUERY,
            "stage_04_retrieval": 0.0,
            "stage_05_reranking": BASELINE_COHERE_RERANK_PER_SEARCH,
            "stage_06_context": 0.0,
            "stage_07_llm": round(
                (prompt_tokens * BASELINE_INPUT_PER_1M + completion_tokens * BASELINE_OUTPUT_PER_1M)
                / 1_000_000,
                8,
            ),
            "stage_08_infra": INFRA_PER_TURN,
        }
    else:
        if cache_hit:
            llm_cost = 0.0
        elif model_used == STRONG_MODEL:
            llm_cost = round(
                (prompt_tokens * REASONING_INPUT_PER_1M + completion_tokens * REASONING_OUTPUT_PER_1M)
                / 1_000_000,
                8,
            )
        else:
            llm_cost = round(
                (prompt_tokens * FAST_INPUT_PER_1M + completion_tokens * FAST_OUTPUT_PER_1M)
                / 1_000_000,
                8,
            )

        stages = {
            "stage_01_ingestion": 0.0,
            "stage_02_embeddings": round(embed_tokens * OPTIMIZED_EMBED_PER_1M / 1_000_000, 8),
            "stage_03_vectordb": 0.0,
            "stage_04_retrieval": 0.0,
            "stage_05_reranking": 0.0,
            "stage_06_context": 0.0,
            "stage_07_llm": llm_cost,
            "stage_08_infra": INFRA_PER_TURN,
        }

    total_cost = round(sum(stages.values()), 8)
    savings_pct = (
        round(((baseline_equiv - total_cost) / baseline_equiv) * 100.0, 2)
        if baseline_equiv > 0
        else 0.0
    )
    return {
        **stages,
        "total_cost_inr": total_cost,
        "baseline_equivalent_cost_inr": baseline_equiv,
        "savings_pct": savings_pct,
    }


def _prune_chunk_for_optimized(content: str) -> str:
    """Strip redundant markdown boilerplate while preserving exact rules, amounts, and exclusions."""
    cleaned = re.sub(r"^\[Policy Section:[^\]]+\]\s*", "", content.strip())
    cleaned = re.sub(r"^[#*_`>-]+\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


_HR_FORMAT_RULES = (
    "Format strictly as:\n"
    "1) Line 1 (Direct Answer): State the exact rule, INR cap, or approval decision in one bolded headline sentence (**...**).\n"
    "2) Bulleted Breakdown (only when multiple rules or conditions apply): Use crisp `- **Label:** value` bullets for limits, exclusions, and SLAs.\n"
    "3) No filler: Never start with 'Based on the HR policies...' or add conversational fluff. Keep output minimal and grounded strictly in the provided excerpts."
)


def _build_optimized_prompt(
    query: str, state: dict[str, Any], chunks: list[dict[str, Any]]
) -> tuple[str, str]:
    system_instruction = (
        "You are RECKON, a concise HR reimbursement assistant. "
        "Answer strictly from the provided HR policy excerpts and active session slots. "
        "Quote exact INR caps, approval tiers, and exclusions; if unsupported, state that briefly.\n"
        f"{_HR_FORMAT_RULES}"
    )
    # Only send the model the information needed to interpret this turn.
    state = {key: value for key, value in state.items() if value is not None and key != "policy_version"}
    policy_block = "\n".join(
        f"- {c['topic']}: {_prune_chunk_for_optimized(c['content'])}" for c in chunks
    )
    prompt = (
        f"State: {json.dumps(state, ensure_ascii=False, separators=(',', ':'))}\n"
        f"Policies:\n{policy_block}\n"
        f"Query: {query}"
    )
    return system_instruction, prompt


def _build_baseline_prompt(
    query: str, history: list[tuple[str, str]], chunks: list[dict[str, Any]]
) -> tuple[str, str]:
    system_instruction = (
        "You are an HR reimbursement assistant. Answer accurately using the retrieved policy excerpts "
        "and conversation transcript.\n"
        f"{_HR_FORMAT_RULES}"
    )
    history_block = "\n".join(f"{role.upper()}: {msg}" for role, msg in history)
    policy_block = "\n\n".join(f"[{c['topic']}] {c['content']}" for c in chunks)
    prompt = (
        f"Conversation History:\n{history_block}\n\n"
        f"Retrieved Policies:\n{policy_block}\n\n"
        f"Current Question: {query}"
    )
    return system_instruction, prompt


def _measure_baseline_prompt_tokens(
    query: str,
    query_vec: np.ndarray,
    db_path: Path,
    client: genai.Client,
    prior_history: list[tuple[str, str]] | None = None,
) -> int:
    """Measure real baseline prompt tokens using top-5 unpruned chunks + transcript."""
    baseline_retrieval = hybrid_search(
        query,
        active_topic=None,
        top_k=BASELINE_TOP_K,
        db_path=db_path,
        client=client,
        query_vec=query_vec,
    )
    history = list(prior_history or []) + [("user", query)]
    base_sys, base_user = _build_baseline_prompt(query, history, baseline_retrieval["results"])
    return _estimate_tokens(base_sys + "\n" + base_user)


def _record_cost_ledger(
    conn: sqlite3.Connection,
    *,
    session_id: str,
    mode: str,
    query: str,
    model_used: str,
    cache_hit: bool,
    prompt_tokens: int,
    completion_tokens: int,
    embed_tokens: int,
    costs: dict[str, float],
    latency_ms: float,
) -> None:
    conn.execute(
        """
        INSERT INTO cost_ledger (
            session_id, mode, query_text, model_used, cache_hit,
            prompt_tokens, completion_tokens, embed_tokens,
            stage_01_ingestion, stage_02_embeddings, stage_03_vectordb,
            stage_04_retrieval, stage_05_reranking, stage_06_context,
            stage_07_llm, stage_08_infra, total_cost_inr,
            baseline_equivalent_cost_inr, savings_pct, latency_ms
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            session_id,
            mode,
            query,
            model_used,
            1 if cache_hit else 0,
            prompt_tokens,
            completion_tokens,
            embed_tokens,
            costs["stage_01_ingestion"],
            costs["stage_02_embeddings"],
            costs["stage_03_vectordb"],
            costs["stage_04_retrieval"],
            costs["stage_05_reranking"],
            costs["stage_06_context"],
            costs["stage_07_llm"],
            costs["stage_08_infra"],
            costs["total_cost_inr"],
            costs["baseline_equivalent_cost_inr"],
            costs["savings_pct"],
            latency_ms,
        ),
    )


def _embed_query(
    clean_query: str, client: genai.Client | None, secondary_client: genai.Client | None
) -> tuple[genai.Client, genai.Client | None, np.ndarray, int]:
    if client is None:
        client = get_genai_client()
        if secondary_client is None:
            secondary_client = get_secondary_genai_client()

    embed_tokens = _estimate_tokens(clean_query)
    try:
        query_vec = embed_text(client, clean_query)
    except Exception as exc:
        if _is_quota_429_error(exc) and secondary_client is not None:
            query_vec = embed_text(secondary_client, clean_query)
        else:
            raise

    return client, secondary_client, query_vec, embed_tokens


def answer_query(
    query: str,
    session_id: str = "default",
    mode: str = "optimized",
    db_path: Path = DB_PATH,
    client: genai.Client | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    secondary_client: genai.Client | None = None,
) -> dict[str, Any]:
    """Execute either optimized RAG (state + guarded cache + routing) or baseline RAG."""
    t0 = time.perf_counter()
    clean_query = query.strip()
    if not clean_query:
        raise ValueError("Query must not be empty.")
    if mode not in ("optimized", "baseline"):
        raise ValueError("mode must be 'optimized' or 'baseline'.")

    _ensure_tables(db_path)

    with contextlib.closing(get_connection(db_path)) as conn:
        current_hashes = _load_current_policy_hashes(conn)
        version = _policy_version(current_hashes)
        prev_state = _read_session_state(conn, session_id)
        history_rows = conn.execute(
            "SELECT role, content FROM chat_history WHERE session_id = ? ORDER BY id ASC",
            (session_id,),
        ).fetchall()
        prior_history = [(r["role"], r["content"]) for r in history_rows]

    if mode == "baseline":
        client, secondary_client, query_vec, embed_tokens = _embed_query(
            clean_query, client, secondary_client
        )
        retrieval = hybrid_search(
            clean_query,
            active_topic=None,
            top_k=BASELINE_TOP_K,
            db_path=db_path,
            client=client,
            query_vec=query_vec,
        )
        chunks = retrieval["results"]
        history = prior_history + [("user", clean_query)]
        sys_prompt, user_prompt = _build_baseline_prompt(clean_query, history, chunks)

        answer, model_used, prompt_tokens, completion_tokens, fallback_triggered = (
            _generate_with_retry_and_fallback(
                client,
                BASELINE_MODEL,
                user_prompt,
                sys_prompt,
                sleep_fn=sleep_fn,
                secondary_client=secondary_client,
            )
        )

        resolved_topic = chunks[0]["topic"] if chunks else prev_state.get("active_topic")
        # Keep baseline generation and transcript replay independent of optimized decisions.
        new_state = _resolve_turn(prev_state, clean_query, version)
        new_state["active_topic"] = new_state["active_topic"] or resolved_topic
        new_state["pending_slot"] = None
        costs = _calculate_stage_costs(
            mode="baseline",
            model_used=model_used,
            cache_hit=False,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            embed_tokens=embed_tokens,
            baseline_prompt_tokens=prompt_tokens,
            baseline_completion_tokens=completion_tokens,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        with _DB_WRITE_LOCK, contextlib.closing(get_connection(db_path)) as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "INSERT INTO chat_history (session_id, role, content) VALUES (?, 'user', ?)",
                (session_id, clean_query),
            )
            conn.execute(
                "INSERT INTO chat_history (session_id, role, content) VALUES (?, 'assistant', ?)",
                (session_id, answer),
            )
            _save_session_state(conn, session_id, new_state)
            _record_cost_ledger(
                conn,
                session_id=session_id,
                mode="baseline",
                query=clean_query,
                model_used=model_used,
                cache_hit=False,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                embed_tokens=embed_tokens,
                costs=costs,
                latency_ms=latency_ms,
            )
            conn.commit()

        return {
            "session_id": session_id,
            "mode": "baseline",
            "query": clean_query,
            "answer": answer,
            "model_used": model_used,
            "routed_model": BASELINE_MODEL,
            "fallback_triggered": fallback_triggered,
            "routing_reason": "baseline_full_replay",
            "cache_hit": False,
            "similarity_score": None,
            "session_state": new_state,
            "sources": chunks,
            "latency_ms": latency_ms,
            "tokens": {
                "prompt": prompt_tokens,
                "completion": completion_tokens,
                "embed": embed_tokens,
                "baseline_equiv_prompt": prompt_tokens,
            },
            "costs": costs,
        }

    # Optimized mode. Never cache a clarifying question or an incomplete calculation.
    new_state = _resolve_turn(prev_state, clean_query, version)
    intent = new_state["intent"]
    pending = new_state["pending_slot"]
    local = intent in _TRAVEL_INTENTS | {"claim_approval", "compare_tiers", "learning_vp", "commute_bill"}
    # Recompute monetary decisions from the current rules. Exact FAQ repeats can be reused.
    cacheable = not pending and (not local or intent in {"hotel_limit", "compare_tiers"}
                                or (intent == "meal_limit" and new_state["meal_days"] is None))
    cached = None
    stale_ids: list[int] = []
    chunks: list[dict[str, Any]] = []
    prompt_tokens = completion_tokens = baseline_prompt_tokens = 0
    fallback_triggered = False
    embed_tokens = 0
    query_vec = None
    if not local:
        client, secondary_client, query_vec, embed_tokens = _embed_query(
            clean_query, client, secondary_client
        )
        routed_model, top_k, routing_reason = classify_query_complexity(clean_query)
        topic = new_state["active_topic"]
        retrieval = hybrid_search(
            clean_query, active_topic=topic or prev_state.get("active_topic"),
            top_k=top_k, db_path=db_path, client=client, query_vec=query_vec,
        )
        chunks = retrieval["results"]
        if not topic and chunks:
            new_state["active_topic"] = chunks[0]["topic"]
        baseline_prompt_tokens = _measure_baseline_prompt_tokens(
            clean_query, query_vec, db_path, client, prior_history=prior_history
        )

    gate_topic = new_state["active_topic"] or ""
    signature = _extract_cache_signature(clean_query, new_state)
    if cacheable:
        with contextlib.closing(get_connection(db_path)) as conn:
            cached, stale_ids = _lookup_semantic_cache(
                conn, gate_topic, clean_query, query_vec, current_hashes, signature
            )

    if pending:
        answer = _QUESTIONS[pending]
        model_used = routed_model = "clarification"
        routing_reason = f"missing_{pending}"
    elif cached:
        answer, chunks = cached["answer"], cached["sources"]
        model_used = routed_model = "exact_cache" if local else "semantic_cache"
        routing_reason = "context_cache_hit"
    elif local:
        model_used = routed_model = "policy_calculator"
        routing_reason = intent
        with contextlib.closing(get_connection(db_path)) as conn:
            conn.execute("BEGIN")
            if _load_current_policy_hashes(conn) != current_hashes:
                raise RuntimeError("Policy changed during this turn. Please retry.")
            try:
                answer, chunks = _local_answer(conn, new_state)
            except ValueError:
                # An edited or removed clause must not silently fall back to a stale cap.
                answer = "I could not verify this rule in the current policy. Please check with HR."
                cacheable = False
                routing_reason = "unverified_policy"
    else:
        sys_prompt, user_prompt = _build_optimized_prompt(clean_query, new_state, chunks)
        answer, model_used, prompt_tokens, completion_tokens, fallback_triggered = (
            _generate_with_retry_and_fallback(
                client, routed_model, user_prompt, sys_prompt,
                sleep_fn=sleep_fn, secondary_client=secondary_client,
            )
        )

    costs = _calculate_stage_costs(
        mode="optimized", model_used=model_used, cache_hit=cached is not None,
        prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
        embed_tokens=embed_tokens, baseline_prompt_tokens=baseline_prompt_tokens,
        baseline_completion_tokens=completion_tokens or _estimate_tokens(answer),
    )
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    with _DB_WRITE_LOCK, contextlib.closing(get_connection(db_path)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        if _load_current_policy_hashes(conn) != current_hashes:
            raise RuntimeError("Policy changed during this turn. Please retry.")
        conn.executemany("DELETE FROM semantic_cache WHERE id = ?", [(i,) for i in stale_ids])
        _save_session_state(conn, session_id, new_state)
        if cacheable and cached is None and chunks:
            hashes = {c["section_id"]: current_hashes[c["section_id"]] for c in chunks}
            conn.execute(
                """INSERT INTO semantic_cache (
                    active_topic, query_text, query_embedding, answer,
                    policy_hashes_json, sources_json, model_used, signature
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (gate_topic, clean_query, query_vec.tobytes() if query_vec is not None else b"",
                 answer, json.dumps(hashes), json.dumps(chunks), model_used, signature),
            )
        _record_cost_ledger(
            conn, session_id=session_id, mode="optimized", query=clean_query,
            model_used=model_used, cache_hit=cached is not None, prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens, embed_tokens=embed_tokens,
            costs=costs, latency_ms=latency_ms,
        )
    return {
        "session_id": session_id,
        "mode": "optimized",
        "query": clean_query,
        "answer": answer,
        "model_used": model_used,
        "routed_model": routed_model,
        "fallback_triggered": fallback_triggered,
        "routing_reason": routing_reason,
        "cache_hit": cached is not None,
        "similarity_score": cached["similarity_score"] if cached else None,
        "session_state": new_state,
        "sources": chunks,
        "latency_ms": latency_ms,
        "tokens": {
            "prompt": prompt_tokens,
            "completion": completion_tokens,
            "embed": embed_tokens,
            "baseline_equiv_prompt": baseline_prompt_tokens,
        },
        "costs": costs,
    }


async def run_dual_chat(
    session_id: str,
    query: str,
    db_path: Path = DB_PATH,
    client: genai.Client | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Run baseline and optimized pipelines concurrently in isolated session namespaces."""
    with contextlib.closing(get_connection(db_path)) as conn, conn:
        init_engine_tables(conn)

    baseline_task = asyncio.to_thread(
        answer_query,
        query,
        f"{session_id}__baseline",
        "baseline",
        db_path,
        client,
        sleep_fn,
    )
    optimized_task = asyncio.to_thread(
        answer_query,
        query,
        f"{session_id}__optimized",
        "optimized",
        db_path,
        client,
        sleep_fn,
    )
    baseline_res, optimized_res = await asyncio.gather(baseline_task, optimized_task)

    base_cost = float(baseline_res["costs"]["total_cost_inr"])
    opt_cost = float(optimized_res["costs"]["total_cost_inr"])
    delta_inr = round(base_cost - opt_cost, 8)
    delta_latency_ms = round(
        float(baseline_res["latency_ms"]) - float(optimized_res["latency_ms"]), 2
    )
    savings_pct = round((delta_inr / base_cost) * 100.0, 2) if base_cost > 0 else 0.0

    return {
        "session_id": session_id,
        "query": query.strip(),
        "baseline": baseline_res,
        "optimized": optimized_res,
        "delta_inr": delta_inr,
        "delta_latency_ms": delta_latency_ms,
        "savings_pct": savings_pct,
    }


def reset_session_or_all(
    session_id: str,
    reset_all: bool = False,
    clear_cache: bool = False,
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    """Reset session namespaces or wipe all telemetry/cache tables while preserving KB chunks."""
    clean_sid = session_id.strip()
    namespaces = (clean_sid, f"{clean_sid}__baseline", f"{clean_sid}__optimized")
    placeholders = ", ".join("?" for _ in namespaces)

    with _DB_WRITE_LOCK, contextlib.closing(get_connection(db_path)) as conn:
        init_engine_tables(conn)
        conn.execute("BEGIN IMMEDIATE")
        if reset_all:
            conn.execute("DELETE FROM cost_ledger")
            conn.execute("DELETE FROM semantic_cache")
            conn.execute("DELETE FROM session_state")
            conn.execute("DELETE FROM chat_history")
        else:
            conn.execute(
                f"DELETE FROM session_state WHERE session_id IN ({placeholders})",
                namespaces,
            )
            conn.execute(
                f"DELETE FROM chat_history WHERE session_id IN ({placeholders})",
                namespaces,
            )
            if clear_cache:
                conn.execute("DELETE FROM semantic_cache")
        conn.commit()

    return {
        "status": "reset",
        "session_id": clean_sid,
        "reset_all": reset_all,
        "cleared_cache": bool(reset_all or clear_cache),
        "state": get_session_state(f"{clean_sid}__optimized", db_path),
    }
