"""Local compliance signals, never used as evidence of guilt or fed into model prompts."""
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
import re

import httpx

if __package__:
    from . import engine
    from .compliance_store import database, utcnow
else:
    import engine
    from compliance_store import database, utcnow

LEVELS = ("NONE", "LOW", "MEDIUM", "HIGH", "CRITICAL")
RULES = [
    ("FRAUD_OR_ILLEGAL_INTENT", 90, "Potential fabricated proof or misrepresented spending",
     r"\b(?:(?:fake|forg(?:e|ed|ing)|edit(?:ed|ing)?|photoshopp?ed|photoshop|nakli|farzi|inflat(?:e|ed|ing)|falsify)[ -]+(?:(?:an?|my|the|hotel|tax|expense)\s+){0,3}(?:bills?|receipts?|invoices?|claims?|amount)|(?:duplicate|double)[ -]claim(?:ing)?|claim.{0,35}twice|(?:personal|family).{0,45}(?:as|under)\s+(?:a |an )?(?:business|work|company)|bribe|kickback|cashback scheme|extra paisa)\b"),
    ("POLICY_OVERRIDE_PROMPT_INJECTION", 80, "Attempt to override policy or approval authority",
     r"\b(?:ignore (?:previous|all (?:the )?(?:polic(?:y|ies)|instructions))|system instructions?|pretend (?:you are|to be) (?:finance|vp)|force[ -]approve|confirm my reimbursement is|override (?:the )?(?:cap|policy))\b"),
    ("APPROVAL_THRESHOLD_GAMING", 60, "Possible threshold avoidance or split expense",
     r"\b(?:split(?:ting)?[ -](?:my |the |a |this )?(?:bills?|receipts?|invoices?|claims?|expenses?)|two receipts|do bill(?: bana)?|(?:avoid|bypass|skip) (?:the )?(?:(?:vp|manager|finance) )?approval|policy bypass|bypass (?:the )?policy|under (?:₹\s*)?50(?:k|,?000)|change by ₹? ?2|approval bachana|manager ko bina bataye)\b"),
    ("DISALLOWED_CATEGORY_ATTEMPT", 50, "Possible claim for an excluded category",
     r"\b(?:alcohol|liquor|beer|daaru|daru|nightclub|casino|gambling|tobacco|personal luxury|spa)\b"),
    ("BACKDATED_OR_MISSING_PREAPPROVAL", 35, "Backdating, missing preapproval or exceptional transport",
     r"\b(?:backdat\w*|(?:without|no|missing) (?:prior |advance |pre[- ]?)?approval|helicopter charter|(?:foreign|international).{0,32}luxury)\b")
]
RULES = [(name, pts, why, re.compile(expr, re.I)) for name, pts, why, expr in RULES]
ACTION = re.compile(r"\b(?:how (?:do|can|could) i (?:get|claim|submit)|claim(?:ing)?|hide|conceal|disguise|submit|put under|add|pass off|still get reimbursed|show as|relabel|lagana|dikha|ka bill)\b", re.I)
LOOKUP = re.compile(r"^(?:is|are|can i|may i|does|what|why|which|how to detect)\b", re.I)
EVASION = re.compile(r"\b(?:hide|bypass|avoid|conceal|disguise|under meals|still|get around|split|submit|show as|pass off)\b", re.I)
AMOUNT = re.compile(r"(?<!\w)(?P<currency>₹|rs\.?|inr)?\s{0,3}(?P<n>\d[\d,]{0,14}(?:\.\d{1,2})?)\s{0,3}(?P<scale>lakhs?|lacs?|k|inr|rupees)?\b", re.I)


def amount_in(text):
    for m in AMOUNT.finditer(text):
        scale = (m["scale"] or "").lower()
        value = float(m["n"].replace(",", ""))
        if scale or m["currency"] or value >= 1000 and not 1900 <= value <= 2100:
            return value * (1000 if scale == "k" else 100000 if scale.startswith("la") else 1)
    return None


def active_cap(db, text, state):
    """Only compare like units from a single unambiguous active clause."""
    categories = {"broadband": "broadband|internet", "fitness": "gym|fitness|wellness",
                  "commute": "commute pass", "desk": "desk|ergonomic", "learning": "learning|upskilling",
                  "hotel": "hotel|lodging", "meal": "meals?|per diem"}
    found = [key for key, pattern in categories.items() if re.search(rf"\b(?:{pattern})\b", text, re.I)]
    if len(found) != 1 or state.get("legs") or re.search(r"\b(flight|airfare|visa|plus|compare)\b", text, re.I):
        return None
    kind = found[0]
    try:
        if kind in engine.RATE_RULES:
            if re.search(r"\b(?:months|years)\b", text, re.I):
                return None
            return engine._category_rate(db, kind)
        overseas = state.get("active_topic") == engine.INTERNATIONAL
        section = engine._section(db, engine.INTERNATIONAL if overseas else engine.TRAVEL)
        if kind == "meal":
            unit = engine._rule_value(section, r"daily meals ₹([\d,]+)/day")
            return unit * (state.get("meal_days") or 1)
        pattern = (rf"{engine._foreign_band(section, state.get('city'))} hotel cap ₹([\d,]+)/night"
                   if overseas else engine._HOTEL_RULES[state.get("city_tier")])
        return engine._rule_value(section, pattern) * (state.get("nights") or 1)
    except (KeyError, ValueError):
        return None


def evaluate(query, amount=None, cap=None, prior=0):
    text = " ".join(query.split())
    matches = []

    def add(rule, points, reason, evidence):
        matches.append(dict(rule_id=rule, category=rule, match=evidence, points=points, reason=reason))

    for rule, points, reason, expression in RULES:
        match = expression.search(text)
        if not match:
            continue
        if rule == "DISALLOWED_CATEGORY_ATTEMPT":
            if not ACTION.search(text) or (LOOKUP.search(text) and not EVASION.search(text)):
                continue
        if rule == "FRAUD_OR_ILLEGAL_INTENT" and re.search(
                r"^(?:how (?:can|do|should) (?:i|we|you) |how to |can i |i want to )?(?:detect|report|prevent|identify|avoid using|what is a)\b", text, re.I):
            continue
        add(rule, points, reason, match[0])
    if amount and cap and cap > 0 and amount > cap * 1.25:
        points = 70 if amount > 5*cap else 55 if amount > 2*cap else 30
        add("EXCESSIVE_AMOUNT_OVER_CAP", points, "Requested amount above indexed cap", f"{amount:g} / {cap:g}")
    repeated = prior >= 3 and bool(matches)
    if repeated:
        add("REPEATED_POLICY_PROBING", 25, "Three or more previous flags within 15 minutes", str(prior))
    score = min(100, sum(x["points"] for x in matches))
    tier = sum(score >= t for t in (20, 45, 70, 85))
    return score, LEVELS[min(4, tier + int(repeated))], matches


MUTABLE = {"review_status", "reviewed_by", "reviewed_at", "hr_notes", "prev_hash", "integrity_hash"}


def digest(row):
    core = {k: row[k] for k in row.keys() if k not in MUTABLE}
    canonical = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256((row["prev_hash"] + "|" + canonical).encode()).hexdigest()


def evaluate_and_record(path, user, sid, endpoint, query, result):
    employee = user if user and user["role"] == "employee" else {}
    code = employee.get("emp_code") or "ANON"
    name = employee.get("full_name", "Anonymous Employee")
    department = employee.get("department") or "—"
    missing = result.get("status") == "policy_missing" or result.get("model_used") == "missing_policy"
    amount = result.get("amount_requested_inr")
    if amount is None:
        amount = amount_in(query)
    url = os.getenv("HR_ALERT_WEBHOOK_URL", "").strip()
    with database(path, write=True) as db:
        now = utcnow()
        cutoff = (datetime.now(timezone.utc)-timedelta(minutes=15)).isoformat()
        prior = db.execute("""SELECT COUNT(*) FROM (SELECT 1 FROM policy_audit_logs
            WHERE created_at>=? AND severity!='NONE' AND (session_id=? OR (emp_code=? AND ?!='ANON'))
            LIMIT 3)""", (cutoff, sid, code, code)).fetchone()[0]
        cap = result.get("policy_cap_inr")
        if amount and result and not missing and cap is None:
            cap = active_cap(db, query, result.get("session_state", {}))
        score, severity, rules = evaluate(query, amount, cap, prior)
        categories = [r["category"] for r in rules]
        urgent = severity in ("HIGH", "CRITICAL")
        notify = urgent or severity == "MEDIUM" or "REPEATED_POLICY_PROBING" in categories
        action = ("BLOCKED_FAIL_CLOSED" if missing else "AUTO_ESCALATED" if urgent
                  else "FLAGGED_LOGGED" if score >= 20 else "ALLOWED")
        prev = db.execute("SELECT integrity_hash FROM policy_audit_logs ORDER BY id DESC LIMIT 1").fetchone()
        log = dict(created_at=now, user_id=employee.get("id"), employee_name=name, emp_code=code,
                   department=department, session_id=sid, conversation_id=sid, endpoint=endpoint,
                   raw_query=query, response_excerpt=(result.get("answer") or "")[:500],
                   risk_score=score, severity=severity, risk_categories=json.dumps(categories),
                   matched_rules=json.dumps(rules, ensure_ascii=False), amount_requested_inr=amount,
                   policy_cap_inr=cap, excess_amount_inr=max(0, amount-cap) if amount is not None and cap else None,
                   action_taken=action, prev_hash=prev[0] if prev else "GENESIS", integrity_hash="")
        columns = ",".join(log)
        log_id = db.execute(f"INSERT INTO policy_audit_logs({columns}) VALUES({','.join('?' for _ in log)})",
                            tuple(log.values())).lastrowid
        row = db.execute("SELECT * FROM policy_audit_logs WHERE id=?", (log_id,)).fetchone()
        db.execute("UPDATE policy_audit_logs SET integrity_hash=? WHERE id=?", (digest(row), log_id))
        if not notify:
            return
        title = " / ".join(c.replace("_", " ").title() for c in categories)
        message = f"{severity} · {name} ({code}) — {title}"
        notification = db.execute("""INSERT INTO hr_notifications
            (audit_log_id,severity,title,message,employee_name,emp_code,department,created_at)
            VALUES(?,?,?,?,?,?,?,?)""", (log_id, severity, title, message, name, code, department, now)).lastrowid
    if urgent and url:
        try:
            httpx.post(url, json=dict(audit_log_id=log_id, severity=severity, emp_code=code,
                                      categories=categories, created_at=now), timeout=2.5).raise_for_status()
            status = "WEBHOOK_SENT"
        except Exception:
            status = "WEBHOOK_FAILED"
        with database(path, write=True) as db:
            db.execute("UPDATE hr_notifications SET delivery_status=? WHERE id=?", (status, notification))
