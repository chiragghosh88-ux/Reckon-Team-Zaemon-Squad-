"""Reconcile rate-card money in decimal INR before storage and at the API boundary."""
from decimal import Decimal
import logging
import math

LOG = logging.getLogger("reckon.finops")
STAGES = ("stage_01_ingestion", "stage_02_embeddings", "stage_03_vectordb", "stage_04_retrieval",
          "stage_05_reranking", "stage_06_context", "stage_07_llm", "stage_08_infra")
LABELS = ("01_kb_ingestion", "02_embeddings", "03_vector_db", "04_retrieval",
          "05_reranking", "06_context_state", "07_llm_inference", "08_infra_allocation")


def reject(field):
    LOG.warning("ledger_validation_failed", extra={"event": "invalid_telemetry", "field": field})
    raise ValueError(f"Invalid telemetry: {field}")


def money(value, field):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        reject(field)
    return Decimal(str(value))


def reconcile(costs, tokens, latency, retrieval=None):
    for key in ("prompt", "completion", "context", "embed"):
        if type(tokens.get(key)) is not int or tokens[key] < 0:
            reject(key)
    for key, value in tokens.items():
        money(value, key)
    money(latency, "latency_ms")
    if retrieval is not None:
        money(retrieval, "retrieval_ms")
    total = sum(money(costs.get(k), k) for k in STAGES)
    if abs(total - money(costs.get("total_cost_inr"), "total_cost_inr")) > Decimal("1e-12"):
        reject("total_cost_inr")
    costs["total_cost_inr"] = float(total)
    return total


def savings(base, optimized):
    delta = base - optimized
    return float(delta), float(round(delta * 100 / base, 2)) if base else 0.0


def records(arm):
    if arm.get("unavailable"):
        return {k: dict(cost_inr=0.0, executed=False, reason="unavailable") for k in LABELS}
    costs = arm["costs"]
    reconcile(costs, arm["tokens"], arm["latency_ms"], arm.get("retrieval_ms"))
    model = arm["model_used"]
    bypass = ("cache_hit" if arm["cache_hit"] else
              "greeting_short_circuit" if model == "greeting" else "deterministic_bypass")
    search = arm.get("retrieval_ms") is not None
    ran = [bool(costs[STAGES[0]]), bool(arm["tokens"]["embed"]), search,
           search or bool(costs[STAGES[3]]), search, bool(arm["tokens"]["context"]),
           bool(arm["tokens"]["prompt"] or arm["tokens"]["completion"]), True]
    reasons = ["amortized", "embedding", "local_sqlite", "policy_lookup", "local_rank_fusion",
               "context_assembly", "model_usage", "allocated"]
    return {label: dict(cost_inr=float(costs[key]), executed=done, reason=reason if done else bypass,
                        display_inr=f"{costs[key]:.4f}")
            for label, key, done, reason in zip(LABELS, STAGES, ran, reasons)}


def validate_pair(pair):
    arms = pair["baseline"], pair["optimized"]
    if pair.get("comparable") is False or any(arm.get("unavailable") for arm in arms):
        if any(pair.get(key) is not None for key in ("savings_pct", "delta_inr", "savings_inr")):
            reject("incomplete_comparison")
        return
    totals = [reconcile(a["costs"], a["tokens"], a["latency_ms"], a.get("retrieval_ms")) for a in arms]
    delta, percent = savings(*totals)
    for key, expected in (("delta_inr", delta), ("savings_inr", delta), ("savings_pct", percent)):
        if pair.get(key) != expected:
            reject(key)
