"""Resolve a single employee message against a compact, per-session policy state."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

if __package__:
    from .config import CITY_ALIASES, METRO_CITIES, NCR_CITIES, TIER2_CITIES
else:
    from config import CITY_ALIASES, METRO_CITIES, NCR_CITIES, TIER2_CITIES


STATE_COLUMNS = {
    "active_topic": "TEXT", "intent": "TEXT", "city_tier": "TEXT", "city": "TEXT",
    "nights": "INTEGER", "meal_days": "INTEGER", "amount": "REAL",
    "pending_slot": "TEXT", "policy_version": "TEXT",
}
TRAVEL = "Domestic Travel & Stay"
INTERNATIONAL = "International Business Travel"
APPROVALS = "Approvals & Payout"
TRAVEL_INTENTS = {"hotel_limit", "hotel_total", "meal_limit", "calculate_trip_limit"}
QUESTIONS = {
    "city": "Which overseas city are you travelling to? Hotel caps vary by destination.",
    "city_tier": "Which city are you travelling to? Reply with a city name, Tier-1 (Metro) or Tier-2.",
    "nights": "How many nights will you stay at the hotel?",
    "meal_days": "How many days of eligible meals should I include? Say 0 for no meals.",
    "amount": "What is the claim amount in rupees?",
}


_NUMBERS = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen twenty"
).split()
_COUNT = r"(?:\d{1,4}|" + "|".join(_NUMBERS) + r")"
CROSS_DEPT = re.compile(
    r"\b(?:cross[- ](?:department(?:al)?|dept)|inter[- ]department(?:al)?|multiple departments|two departments)\b", re.I
)
LEARNING = re.compile(r"\b(?:courses?|learning|upskill\w*|training|exams?|certification)\b", re.I)
_TIER1 = r"\btier[\s‐‑–-]?(?:1|one|i)\b"
_TIER2 = r"\btier[\s‐‑–-]?(?:2|two|ii)\b"
_CITIES = {city: "Metro" for city in METRO_CITIES + NCR_CITIES} | {city: "Tier-2" for city in TIER2_CITIES}
_FOREIGN = re.compile(r"\b(?:international|foreign|overseas|abroad|outside india)\b")
_FOREIGN_CITIES = (
    "london", "paris", "new york", "tokyo", "singapore", "dubai", "abu dhabi",
    "berlin", "frankfurt", "sydney", "melbourne", "amsterdam", "seoul", "bangkok",
    "hong kong", "san francisco", "los angeles", "toronto", "boston", "chicago",
    "zurich", "kuala lumpur", "rome", "doha", "madrid", "bali", "shanghai",
)
_CITIES.update({alias: _CITIES[name] for alias, name in CITY_ALIASES.items()})
_CITIES.update(dict.fromkeys(_FOREIGN_CITIES, "International"))
_CITY_PATTERN = re.compile(r"\b(?:" + "|".join(map(re.escape, sorted(_CITIES, key=len, reverse=True))) + r")\b")
_MONEY = re.compile(r"(?:₹|\brs\.?|\binr)\s*(\d[\d,]*(?:\.\d{1,2})?)(?!\d|\.\d)")
_PLAIN_AMOUNT = re.compile(r"(?<![\w.-])\d[\d,]*(?:\.\d{1,2})?(?!\w|\.\d)")


def _location(text: str) -> tuple[str | None, str | None]:
    text = re.sub(rf"\bnot\s+(?:metro|{_TIER1}|{_TIER2})\b", "", text)
    # In "change city from Mumbai to Pune" only the destination is a new input.
    origin = re.search(rf"\bfrom\s+(?:{_CITY_PATTERN.pattern}|{_TIER2}|{_TIER1}|metro)\s+to\s+", text)
    if origin:
        text = text[origin.end():]
    match = _CITY_PATTERN.search(text)
    city = match.group() if match else None
    if city:
        city = CITY_ALIASES.get(city, city)
        return ("NCR" if city == "ncr" else city.title()), _CITIES[city]
    if re.search(_TIER2, text):
        tier = "Tier-2"
    elif re.search(_TIER1, text) or re.search(r"\bmetro\b(?!\s+pass)", text):
        tier = "Metro"
    else:
        tier = _CITIES.get(city)
    return None, tier


def _extract_amount(text: str, *, allow_small: bool = False) -> float | None:
    money = _MONEY.search(text)
    if money:
        token = money[1]
    else:
        cleaned = re.sub(r"\b\d+\s+(?:(?:hotel|meal) )?(?:days?|nights?)\b", "", text)
        token = _PLAIN_AMOUNT.search(re.sub(rf"{_TIER1}|{_TIER2}", "", cleaned))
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
    slots = required.get(state["intent"], ())
    if state["active_topic"] == INTERNATIONAL and "city_tier" in slots and not state["city"]:
        return "city"
    return next((k for k in slots if state[k] is None), None)


def _quantity(text: str, units: str) -> int | None:
    """Understand both '2 nights' and 'change hotel nights to 2'."""
    change = re.search(
        rf"\bfrom\s+{_COUNT}\s+{units}\s+to\s+({_COUNT})\b", text
    )
    if change:
        return _count(change[1])
    explicit = _count(text, units)
    if explicit is not None:
        return explicit
    match = re.search(rf"\b{units}\s*(?:from\s+{_COUNT}\s+)?(?:to|=|:|should be|is|are)\s*({_COUNT})\b", text)
    return _count(match[1]) if match else None


@dataclass(frozen=True)
class _TravelInputs:
    """Only facts from this message. None means unspecified, zero meal days is explicit."""

    city: str | None
    tier: str | None
    nights: int | None
    meal_days: int | None
    hotel: bool
    meals: bool
    total: bool
    trip: bool


def _trip_location(text: str, pending: str | None, overseas: bool) -> tuple[str | None, str | None]:
    # A departure city must not set the destination or the reimbursement band.
    target = re.split(r"\bfrom [a-z.' -]+? to ", text, maxsplit=1)[-1]
    # On an international request a domestic origin is not a destination.
    if _FOREIGN.search(text):
        target = re.sub(rf"\bfrom\s+(?:{_CITY_PATTERN.pattern})\b", "", target)
    city, tier = _location(target)
    if tier in ("Metro", "Tier-2") and _FOREIGN.search(text):
        return None, "International"
    if not tier and re.search(r"\b(?:domestic|within india)\b", text):
        return None, None
    if tier or not (_FOREIGN.search(text) or overseas):
        return city, tier

    # Accept unlisted destinations only in an explicitly international conversation.
    place = re.search(
        r"\b(?:in|to|destination is|destination:)\s+"
        r"([a-z][a-z.'-]*(?: [a-z][a-z.'-]*){0,2}?)(?= (?:for|with|and|from|instead|\d)|[,?.!]|$)",
        text,
    )
    name = text.strip(" .!?") if pending == "city" else ""
    if place:
        name = place[1].strip(".")
    reserved = rf"\b(?:{_COUNT}|days?|nights?|meals?|hotels?|trip|international|foreign|overseas|abroad|forex|visa|it|inr|what|about|city|india|which|domestic)\b"
    if re.fullmatch(r"[a-z][a-z.'-]*(?: [a-z][a-z.'-]*){0,2}", name) and not re.search(reserved, name):
        return name.title(), "International"
    return None, "International" if _FOREIGN.search(text) else None


def _travel_inputs(text: str, pending: str | None, overseas: bool) -> _TravelInputs:
    city, tier = _trip_location(text, pending, overseas)
    text = re.sub(rf"{_TIER1}|{_TIER2}", "", text)
    nights = _quantity(text, r"(?:hotel )?nights?")
    days = _quantity(text, r"(?:eligible )?(?:meals?|per[- ]diem) days?")
    if days is None:
        days = _quantity(text, r"(?:trip )?days?")
    if re.search(r"\b(?:no|without|remove|exclude) meals?\b", text):
        days = 0
    if pending == "nights" and nights is None:
        nights = _count(text)
    if pending == "meal_days" and days is None:
        days = _count(text)
    hotel = bool(re.search(r"\b(?:hotels?|lodging|stay|nightly|nights?|accommodation)\b", text))
    meals = bool(re.search(r"\b(?:meals?|food|per[- ]diem)\b", text))
    total = bool(re.search(r"\b(?:total|combined|budget|calculate|altogether|entire|whole)\b", text))
    trip = bool(re.search(r"\btrip\b", text)) and (total or "how much" in text)
    if (tier == "International" or overseas) and re.search(r"\b(?:trip|travel)\b", text):
        trip = trip or not ((hotel or meals) and nights is None)
    if tier == "International" and days is not None and not meals and nights is None:
        # "London 3 days" supplies per-diem days, not a hotel night count.
        trip = True
    if meals and not hotel and nights is None and days is not None:
        trip = False
    return _TravelInputs(city, tier, nights, days, hotel, meals, total, trip)


def _trip_turn(
    prev: dict[str, Any], text: str, inputs: _TravelInputs, version: str
) -> dict[str, Any]:
    """Only replace stated inputs. Amount and the next question are derived every turn."""
    city, tier = inputs.city, inputs.tier
    nights, days = inputs.nights, inputs.meal_days
    state = dict.fromkeys(STATE_COLUMNS)
    state.update(prev)
    state.update(active_topic=TRAVEL, policy_version=version, amount=None)
    old = prev.get("intent")

    if tier:
        # A tier change may invalidate a named city. A same-tier reply does not.
        if city or tier != prev.get("city_tier"):
            state["city"] = city
        state["city_tier"] = tier
    elif re.search(r"\b(?:domestic|within india)\b", text) and prev.get("city_tier") == "International":
        state.update(city=None, city_tier=None)
    elif re.search(r"\b(?:destination|city (?:to|from)|(?:a different|another|new) city|hotel in|stay in|travell?ing to)\b", text):
        state.update(city=None, city_tier="International" if prev.get("active_topic") == INTERNATIONAL else None)
    if nights is not None:
        state["nights"] = nights or None  # A zero-night hotel booking needs clarification.
    if days is not None:
        state["meal_days"] = days

    if state["city_tier"] == "International":
        state["active_topic"] = INTERNATIONAL
    hotel_only = inputs.hotel and not inputs.meals and nights is None
    has_hotel = inputs.hotel or state["nights"] is not None
    has_meals = inputs.meals or state["meal_days"] is not None
    if hotel_only and state["nights"] and re.search(r"\b(?:cost|how much|total)\b", text) and "per night" not in text:
        intent = "hotel_total"
    elif hotel_only and re.search(r"\b(?:per night|nightly|hotel limit|hotel cap)\b", text):
        intent = "hotel_limit"
        state.update(nights=None, meal_days=None)
    elif old == "calculate_trip_limit" or inputs.trip or (has_meals and has_hotel):
        intent = "calculate_trip_limit"
        # Preserve Golu's explicit 'N nights plus daily meals' shorthand once.
        # A later correction to nights must never silently change the meal count.
        if state["active_topic"] == TRAVEL and state["meal_days"] is None and nights and re.search(r"\bdaily meals?\b", text):
            state["meal_days"] = nights
    elif inputs.meals or days is not None:
        intent = "meal_limit"
    elif inputs.hotel or nights is not None:
        intent = "hotel_total" if nights is not None or inputs.total or "for my stay" in text else "hotel_limit"
    else:
        intent = old or "hotel_limit"
    state["intent"] = intent
    state["pending_slot"] = _required_slot(state)
    return state


def resolve_turn(prev: dict[str, Any], query: str, version: str) -> dict[str, Any]:
    """Choose the topic before merging a reply so a new claim cannot inherit an old trip."""
    text = query.casefold()
    if re.search(r"\b(?:new (?:(?:(?:foreign|international|overseas) )?trip|(?:travel )?claim|question)|separate question|start over|forget (?:that|the trip))\b", text):
        prev = {}
    old = prev.get("intent")
    pending = prev.get("pending_slot")
    travel = old in TRAVEL_INTENTS or (
        prev.get("active_topic") == TRAVEL and (old is None or prev.get("nights") is not None)
    )
    overseas = prev.get("active_topic") == INTERNATIONAL
    travel = travel or overseas
    inputs = _travel_inputs(text, pending, overseas)
    city, tier = inputs.city, inputs.tier
    hotel, meals = inputs.hotel, inputs.meals
    nights, days = inputs.nights, inputs.meal_days
    approval = bool(re.search(r"\b(?:approv(?:e|es|al|er)|signs? off|reviews?)\b", text))
    amount = _extract_amount(text, allow_small=approval or pending == "amount" or old in {
        "claim_approval", "commute_bill", "learning_vp"
    })
    state = dict.fromkeys(STATE_COLUMNS)
    state.update(policy_version=version, amount=amount)

    # Retain the claim type across amount-only corrections without adding state columns.
    cross = CROSS_DEPT.search(text)
    correcting = re.fullmatch(r"(?:actually |make it |what about |actually make it )?(?:₹|rs\.?|inr)?\s*[\d,.]+[ ?.]*", text)
    if old in {"cross_approval", "cross_learning", "foreign_approval"} and correcting and amount is not None:
        state.update(active_topic=APPROVALS, intent=old)
        return state
    if cross and (amount is not None or (approval and not (nights or days))):
        state.update(active_topic=APPROVALS, intent="cross_learning" if LEARNING.search(text) else "cross_approval",
                     pending_slot="amount" if amount is None else None)
        return state
    if approval and amount is not None and LEARNING.search(text):
        state.update(active_topic="Upskilling & Exams", intent="learning_vp")
        return state
    for pattern, topic, intent in (
        (r"broadband|internet|wi-?fi", "Remote & Home Desk", "broadband"),
        (r"desk|chair|ergonomic|monitor", "Remote & Home Desk", "desk"),
        (r"course|training|learning|upskill\w*|exam|certification|vp", "Upskilling & Exams", "learning"),
        (r"commut\w*|transit|metro pass", "Local Transit & Fitness", "commute"),
        (r"fitness|wellness|gym", "Local Transit & Fitness", "fitness"),
        (r"payout|settlement|payroll|sla", APPROVALS, "payout"),
    ):
        if re.search(rf"\b(?:{pattern})\b", text):
            if approval and amount is not None and intent != "learning":
                intent = "claim_approval"
            if intent == "commute" and "single" in text and "bill" in text and amount is not None:
                intent = "commute_bill"
            if intent == "learning" and ("vp" in text or approval) and amount is not None:
                intent = "learning_vp"
            state.update(active_topic=topic, intent=intent)
            return state

    if (re.search(r"\b(?:cities|city list)\b", text) and
            re.search(rf"{_TIER1}|{_TIER2}|\bmetro\b|\btiers?\b", text)):
        first = bool(re.search(rf"{_TIER1}|\bmetro\b", text))
        second = bool(re.search(_TIER2, text))
        requested = None if first == second else ("Metro" if first else "Tier-2")
        state.update(active_topic=TRAVEL, intent="city_list", city_tier=requested)
        return state

    correction = bool(re.search(r"\b(?:actually|instead|change|make|meant|sorry|what about|what if)\b", text))
    followup = bool(re.search(r"\b(?:that|it|this|those|what about|and|what if)\b", text))
    if overseas and not tier and re.search(r"\b(?:domestic|within india)\b", text):
        return _trip_turn(prev, text, inputs, version)
    foreign = tier == "International" or (overseas and not tier)
    guidance = re.search(
        r"\b(?:flights?|airfare|visas?|forex|exchange rate|currency|polic(?:y|ies)|guidelines|rules|thresholds?)\b",
        text,
    )
    if foreign and approval and amount is not None and not (hotel or meals):
        state.update(active_topic=APPROVALS, intent="foreign_approval")
        return state
    if foreign and nights is None and days is None and (guidance or (approval and not followup)):
        if overseas:
            state.update(prev, policy_version=version)
        if city and city != state.get("city"):
            state["amount"] = None
        state.update(active_topic=INTERNATIONAL, city_tier="International", city=city or state.get("city"),
                     intent="international_rules", pending_slot=None)
        return state
    if foreign and not _MONEY.search(text) and (
        hotel or meals or nights is not None or days is not None or tier or pending or
        inputs.trip or correction or inputs.total or (approval and followup)
    ):
        return _trip_turn(prev if travel else {}, text, inputs, version)
    if old in {"commute_bill", "learning_vp"} and amount is not None and not (hotel or meals or approval):
        state.update(active_topic=prev["active_topic"], intent=old)
    elif approval and not (hotel or meals or nights is not None or inputs.trip or (travel and (inputs.total or tier))):
        if amount is None and travel and prev.get("amount") is not None and followup:
            # Keep the trip editable after "Who approves it?" and reprice from the current rules.
            return _trip_turn(prev, text, inputs, version)
        if not re.search(r"\b(?:bands|tiers|rules|thresholds|levels|process|compare)\b", text):
            state.update(active_topic=APPROVALS, intent="claim_approval")
        else:
            state.update(active_topic=APPROVALS, intent="policy_question")
    elif old == "claim_approval" and (amount is not None or pending) and not (hotel or meals or tier):
        state.update(active_topic=APPROVALS, intent=old)
    elif re.search(r"\b(?:gst|tax(?:es)?|receipt\w*|alcohol|refund|installation|documents?|documentation)\b", text):
        if travel and followup:
            state.update(prev, pending_slot=None, policy_version=version)
        state["intent"] = "policy_question"
        if hotel or meals:
            state.update(active_topic=TRAVEL, nights=nights, meal_days=days)
        if tier:
            state.update(city=city, city_tier=tier)
    elif (hotel or tier or pending == "city_tier") and (
        re.search(r"\b(?:compare|versus|vs|both tiers|show both)\b", text)
        or (re.search(_TIER2, text) and ("metro" in text or re.search(_TIER1, text)) and "not" not in text)
    ):
        state.update(active_topic=TRAVEL, intent="compare_tiers")
    elif _MONEY.search(text) and (hotel or meals or travel):
        state.update(intent="expense_question", active_topic=INTERNATIONAL if foreign else TRAVEL, city=city if tier else prev.get("city"),
                     city_tier=tier or prev.get("city_tier"), nights=nights, meal_days=days)
    elif (
        hotel or meals or nights is not None or inputs.trip
        or (tier and text.strip(" .!?") in _CITIES)
        or (tier and re.fullmatch(rf"(?:{_TIER1}|{_TIER2}|metro)[ .!?]*", text))
        or (travel and (tier or pending or days is not None or inputs.total or correction))
    ):
        return _trip_turn(prev if travel else {}, text, inputs, version)
    elif amount is not None and old in {"commute", "learning", "desk", "broadband", "fitness"}:
        state.update(active_topic=prev["active_topic"], intent=old)
    elif followup and old and not travel:
        state.update(prev, pending_slot=None, policy_version=version, intent="policy_question")
    else:
        state.update(intent="policy_question", city=city, city_tier=tier)
    state["pending_slot"] = _required_slot(state)
    return state
