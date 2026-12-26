"""Date and leg extraction. Rates are supplied only by the active SQLite index."""
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo
import re

if __package__:
    from . import conversation as c
else:
    import conversation as c

MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()
MONTH = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
DAY = r"\d{1,2}(?:st|nd|rd|th)?"
DATES = re.compile(rf"\b(?:today|tomorrow|yesterday|\d{{4}}-\d{{2}}-\d{{2}}|\d{{1,2}}/\d{{1,2}}/\d{{4}}|"
                   rf"(?:{DAY}\s+{MONTH}|{MONTH}\s+{DAY})(?:,?\s+\d{{4}})?)\b", re.I)


class Clarify(ValueError):
    pass


def today():
    return datetime.now(ZoneInfo("Asia/Kolkata")).date()


def dates(query, reference=None):
    ref = reference or today()
    values = []
    for token in DATES.findall(query.lower()):
        try:
            if token in ("today", "tomorrow", "yesterday"):
                value = ref + timedelta(days={"today": 0, "tomorrow": 1, "yesterday": -1}[token])
            elif "/" in token:
                value = datetime.strptime(token, "%d/%m/%Y").date()
            elif "-" in token:
                value = date.fromisoformat(token)
            else:
                parts = re.sub(r"(?<=\d)(?:st|nd|rd|th)|,", "", token).split()
                day, month = parts[:2] if parts[0].isdigit() else parts[1::-1]
                value = date(int(parts[2]) if len(parts) > 2 else ref.year,
                             MONTHS.index(month[:3]) + 1, int(day))
        except ValueError:
            raise Clarify("Please provide a valid calendar date.") from None
        values.append(value.isoformat())
    return values


def prepare(query, prev, version):
    values = dates(query)
    clean = DATES.sub(" ", query).strip()
    clean = re.sub(r"\b(?:excluding meals|room only)\b", "without meals", clean, flags=re.I)
    state = c.resolve_turn({} if prev.get("legs") else prev, clean, version)
    if not values and prev.get("dates") and state["intent"] in c.TRAVEL_INTENTS and not re.search(
            r"new trip|start over|separate question", clean, re.I):
        values = prev["dates"]
    if values:
        state["dates"] = values
    if len(values) == 2 and values[0] > values[1]:
        raise Clarify("Please give a checkout date after the arrival date.")
    if len(values) == 2 and (state["intent"] in c.TRAVEL_INTENTS or "trip" in clean.lower()):
        span = (date.fromisoformat(values[1]) - date.fromisoformat(values[0])).days
        if not state.get("legs"):
            if state["nights"] is None and span and state["intent"] != "meal_limit":
                state["nights"] = span
                if state["intent"] == "hotel_limit":
                    state["intent"] = "hotel_total"
                state["pending_slot"] = c._required_slot(state)
            if (state["nights"] or 0) > span or (state["meal_days"] or 0) > span+1:
                raise Clarify("The nights or meal days exceed the travel dates. Please confirm the counts.")
    return clean, state


def check_window(conn, state):
    row = conn.execute("SELECT markdown FROM policy_versions WHERE active=1").fetchone()
    if not row:
        raise ValueError("active policy document")
    policy = re.sub(r"(?im)^\s*(?:effective|valid)(?: date)?\s*:\s*(\d{4}-\d{2}-\d{2})(?:\s+(?:to|through|until)\s+(\S+))?",
                    lambda m: "Effective from: " + m[1] + ("\nEffective until: " + m[2] if m[2] else ""), row[0])
    for label, sign in (("from", -1), ("to|until|through", 1)):
        matches = re.findall(rf"(?im)^\s*(?:effective|valid)[ _-]+(?:{label})\s*:?\s*(\S+)", policy)
        for limit in matches:
            try:
                bound = date.fromisoformat(limit)
            except ValueError:
                raise ValueError("policy effective date") from None
            for day in state.get("dates") or [today().isoformat()]:
                if (date.fromisoformat(day)-bound).days * sign > 0:
                    raise ValueError("policy coverage on " + day)


def parse_legs(text, prev):
    text = text.casefold()
    old = prev.get("legs")
    cities = list(c._CITY_PATTERN.finditer(text))
    if old and not re.search(r"\b(?:new trip|start over)\b", text):
        target = re.search(r"\bleg\s*(\d+)\b", text)
        if target or (len(cities) <= 1 and re.search(r"\b(?:nights?|meal days?|transport|approves?|total)\b", text)):
            legs = [dict(leg) for leg in old]
            if not target and not cities and re.search(r"approves?|total", text) and not re.search(r"nights?|days?", text):
                return legs
            city, tier = c._location(text)
            indices = [int(target[1])-1] if target else [i for i, leg in enumerate(legs) if leg["city"] == city]
            if len(indices) != 1 or not 0 <= indices[0] < len(legs):
                raise Clarify("Which leg should change? Include its number or city.")
            leg = legs[indices[0]]
            if city:
                leg.update(city=city, tier_or_country=tier)
            leg.update(quantities(re.sub(r"leg\s*\d+", "", text)))
            return legs
    if not re.search(r"\bnights?\b", text) or (len(cities)<2 and len(re.findall(r"\bnights?\b", text))<2):
        return None
    if re.search(r"\bfrom .+? to ", text) and len(re.findall(r"\bnights?\b", text)) == 1:
        return None
    pieces = re.split(r"\s*(?:;|,(?!\d{3})|\+|\band\b|\bthen\b|\bplus\b)\s*", text)
    groups = []
    for part in pieces:
        if not part:
            continue
        if not groups or (c._CITY_PATTERN.search(part) or re.search(r"\bnights?\b", part)) and (
                c._CITY_PATTERN.search(groups[-1]) and re.search(r"\bnights?\b", groups[-1])):
            groups.append(part)
        else:
            groups[-1] += " " + part
    legs = []
    for part in groups:
        city, tier = c._location(part)
        if not city:
            raise ValueError("city/tier for " + part[:64])
        qty = quantities(part)
        if len(c._CITY_PATTERN.findall(part)) != 1 or "hotel_nights" not in qty:
            raise Clarify("Please list each city with its own hotel nights and meal days.")
        legs.append(dict({"city": city, "tier_or_country": tier, "transport": 0, "meal_days": 0}, **qty))
    if len(legs)<2:
        raise Clarify("Please separate each city and its nights with a semicolon.")
    return legs


def quantities(text):
    inputs = c._travel_inputs(text, None, False)
    values = {}
    if inputs.nights is not None:
        values["hotel_nights"] = inputs.nights
    if inputs.meal_days is not None:
        values["meal_days"] = inputs.meal_days
    elif inputs.meals:
        raise Clarify("Please specify meal days for each leg.")
    if "transport" in text:
        match = re.search(r"transport\s*(?:of|to|:)?\s*(?:₹|inr)?\s*([\d,]+)", text)
        if not match:
            raise Clarify("Please give the transport amount in INR for this leg.")
        values["transport"] = int(match[1].replace(",", ""))
    return values


def missing_place(text, prev, state):
    q = text.casefold().strip(" ?.!")
    if re.search(r"\btier[ -]?(?:[3-9]|iii|three)\b", q):
        raise ValueError("unsupported city tier " + q[:70])
    if state["city"] and state["city_tier"] == "International" and state["city"].casefold() not in c._FOREIGN_CITIES:
        raise ValueError("destination/country " + state["city"])
    # Check an explicit destination independently of a recognised origin.
    route = re.search(r"\bfrom .+? to ([a-z][a-z .'-]*?)(?: for | with |$)", q)
    if route and c._CITY_PATTERN.search(q) and not c._location(route[1])[1]:
        raise ValueError("destination " + route[1])
    if c._CITY_PATTERN.search(q) or "unlisted city" in q:
        return
    match = re.search(r"\b(?:in|to|for) ([a-z][a-z.'-]*(?: [a-z.'-]+){0,2}?)(?= (?:for|with|and|hotel|trip|instead|\d)|$)", q)
    if match and re.search(r"hotel|night|meal|trip|travel|destination|city|per diem", q):
        place = match[1]
        if not re.search(r"\b(?:my|the|a|an|this|that|tier|metro|hotel|meals?|travel|days?|nights?|india|domestic|international|foreign|today|tomorrow|approval|business|stay|one|two|three|four|five|six|seven|eight|nine|ten)\b", place):
            raise ValueError(f"city/tier or country {place}. If domestic, specify the city tier")
    prefix = re.match(r"^(?:what about |how about )?([a-z]+)(?: (?:hotel|trip|meal)\b|$)", q)
    if prefix and (re.search(r"hotel|trip|meal", q) or (prev.get("intent") in c.TRAVEL_INTENTS
            and "about " in q)) and prefix[1] not in {
        "a", "an", "the", "my", "this", "that", "our", "hotel", "meal", "meals", "calculate", "new",
        "domestic", "foreign", "international", "overseas", "metro", "tier", "trip", "daily", "combined",
        "change", "update", "make", "only", "actually", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "compare", "both", "and", "plus", "per", "business", "what", "which", "your", "total", "no",
    }:
        raise ValueError("city/tier or country " + prefix[1])
    if (prev.get("pending_slot") in ("city", "city_tier") and re.fullmatch(r"[a-z]{3,}", q)
            and not state["city"] and q not in {"metro", "domestic", "international", "overseas", "foreign"}
            and state["intent"] in c.TRAVEL_INTENTS):
        raise ValueError("city/tier " + q)


def country_matches(city, country):
    aliases = {"London": {"uk", "united kingdom"}, "Tokyo": {"japan"}, "Paris": {"france"},
               "Singapore": {"singapore"}, "Dubai": {"uae", "united arab emirates"},
               "New York": {"us", "usa", "united states"}}
    return country.casefold() in aliases.get(city, set())
