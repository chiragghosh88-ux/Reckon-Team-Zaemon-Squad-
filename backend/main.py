"""FastAPI server and API endpoints for RECKON HR reimbursement RAG assistant."""

from __future__ import annotations

import asyncio
import contextlib
from html import escape
from collections import Counter
import json
if __package__:
    from . import policy_store, finops, itinerary, auth, hr, risk_monitor, regional
    from .retrieval import close_policy_reader
else:
    import policy_store, finops, itinerary, auth, hr, risk_monitor, regional
    from retrieval import close_policy_reader
import logging
import subprocess
import sys
import threading
import tempfile
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

try:
    from backend.policy_pdf import MAX_PDF_BYTES, draft_from_pdf
    from backend.language import quick_reply
    from backend import config
    from backend.access import require_admin, require_employee, session_id_for
    from backend.config import DB_PATH, POLICIES_PATH, STATIC_DIR
    from backend.engine import (
        answer_query,
        ensure_engine_tables,
        init_engine_tables,
        invalidate_stale_cache,
        reset_session_or_all,
        run_dual_chat,
        session_namespaces,
    )
    from backend.ingest import get_connection, ingest_policies, parse_policy_sections
except ImportError:
    from policy_pdf import MAX_PDF_BYTES, draft_from_pdf
    from language import quick_reply
    import config
    from access import require_admin, require_employee, session_id_for
    from config import DB_PATH, POLICIES_PATH, STATIC_DIR
    from engine import (
        answer_query,
        ensure_engine_tables,
        init_engine_tables,
        invalidate_stale_cache,
        reset_session_or_all,
        run_dual_chat,
        session_namespaces,
    )
    from ingest import get_connection, ingest_policies, parse_policy_sections

logger = logging.getLogger("reckon")

STAGE_KEYS = (
    "stage_01_ingestion",
    "stage_02_embeddings",
    "stage_03_vectordb",
    "stage_04_retrieval",
    "stage_05_reranking",
    "stage_06_context",
    "stage_07_llm",
    "stage_08_infra",
)


_kb_lock = threading.Lock()
_kb_ready = None
_compliance_ready = None
_compliance_lock = threading.Lock()


def _ensure_compliance():
    """Also cover ASGI hosts that omit lifespan events. Shared restores bootstrap separately."""
    global _compliance_ready
    if _compliance_ready == DB_PATH and DB_PATH.exists():
        return
    with _compliance_lock:
        if _compliance_ready != DB_PATH or not DB_PATH.exists():
            auth.bootstrap(DB_PATH)
            _compliance_ready = DB_PATH


def _kb_stamp():
    if not POLICIES_PATH.exists():
        return None
    policy = POLICIES_PATH.stat()
    db = DB_PATH.stat()
    return (POLICIES_PATH, policy.st_dev, policy.st_ino, policy.st_size, policy.st_mtime_ns,
            policy.st_ctime_ns, DB_PATH, db.st_dev, db.st_ino)


def _ensure_kb_ready() -> None:
    """Sync once per policy file revision. Ingestion verifies each section by SHA-256."""
    global _kb_ready
    if _kb_ready is not None and DB_PATH.exists() and _kb_stamp() == _kb_ready:
        return
    with _kb_lock:
        ensure_engine_tables(DB_PATH)
        stamp = _kb_stamp()
        if stamp is None or stamp == _kb_ready:
            return
        summary = ingest_policies(policies_path=POLICIES_PATH, db_path=DB_PATH)
        _kb_ready = stamp  # An edit during ingestion forces another sync next time.
        if summary.get("embedded", 0) > 0:
            logger.info("Synced policies into SQLite: %s", summary)


@asynccontextmanager
async def lifespan(application: FastAPI):
    if getattr(application.state, "shared_storage", False):
        # Restore the current shared policy before the first ingestion.
        yield
        return
    _ensure_compliance()
    try:
        _ensure_kb_ready()
    except RuntimeError as exc:
        logger.warning("Startup auto-ingestion skipped: %s", type(exc).__name__)
    yield


app = FastAPI(title="RECKON · Cost-Efficient HR Assistant", lifespan=lifespan)
app.include_router(auth.router)
app.include_router(hr.router)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.middleware("http")
async def private_api_responses(request: Request, call_next):
    if (request.url.path.startswith(("/api/chat", "/api/auth/", "/api/hr/"))
            and not getattr(app.state, "shared_storage", False) and _compliance_ready != DB_PATH):
        await run_in_threadpool(_ensure_compliance)
    response = await call_next(request)
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "private, no-store"
    return response


class TripLeg(BaseModel):
    city: str = Field(pattern=r"^[A-Za-z .'-]{1,64}$")
    tier_or_country: str | None = Field(default=None, max_length=48)
    hotel_nights: int = Field(ge=0, le=366)
    meal_days: int = Field(default=0, ge=0, le=367)
    transport: int = Field(default=0, ge=0, le=100000000)


class TripInput(BaseModel):
    legs: list[TripLeg] | None = Field(default=None, min_length=1, max_length=40)


class ChatRequest(TripInput):
    session_id: str = Field(min_length=1, max_length=96)
    query: str = Field(min_length=1)
    mode: Literal["optimized", "baseline"] = "optimized"


class DualChatRequest(TripInput):
    allow_partial: bool = False
    local_fallback: bool = False
    stream: bool = False
    session_id: str = Field(min_length=1, max_length=96)
    query: str = Field(min_length=1)


class ResetRequest(BaseModel):
    session_id: str | None = None
    reset_session_data: bool = False
    reset_all: bool = False
    clear_cache: bool = False


class PolicyUploadRequest(BaseModel):
    content: str = Field(min_length=1)
    filename: str = Field(default="policies.md", min_length=1)


def _format_chat_response(result: dict[str, Any]) -> dict[str, Any]:
    if result.get("unavailable"):
        return result
    costs = result["costs"]
    cost_breakdown = {k: v for k, v in costs.items() if k.startswith("stage_")}
    citations = [
        {
            "section_id": src["section_id"],
            "topic": src["topic"],
            "score": src["score"],
        }
        for src in result["sources"]
    ]
    return {
        "answer": result["answer"],
        "status": result.get("status", "policy_missing" if result["model_used"] == "missing_policy" else "ok"),
        "missing_parameter": result.get("missing_parameter"),
        "stages": finops.records(result),
        "citations": citations,
        "state": result["session_state"],
        "trip_span": itinerary.trip_span(result["session_state"]),
        "model_used": result["model_used"],
        "routed_model": result.get("routed_model", result["model_used"]),
        "cache_hit": result["cache_hit"],
        "latency_ms": result["latency_ms"],
        "retrieval_ms": result.get("retrieval_ms"),
        "provider_events": result.get("provider_events", {}),
        "cost_breakdown_inr": cost_breakdown,
        "total_turn_cost_inr": costs["total_cost_inr"],
        "baseline_equivalent_cost_inr": costs["baseline_equivalent_cost_inr"],
        "baseline_estimate_inr": costs["baseline_stages"] if result["mode"] == "optimized" else None,
        "savings_pct": costs["savings_pct"],
        "routing_reason": result["routing_reason"],
        "fallback_triggered": result["fallback_triggered"],
        "tokens": result["tokens"],
        "policy_grounded": len(citations) > 0,
        "verified_citations": len(citations),
        "mode": result["mode"],
        "session_id": result["session_id"],
    }


def _raise_http_for_engine_error(exc: Exception, events: Counter | None = None) -> None:
    # Do not echo provider errors, URLs or credentials to clients or benchmark logs.
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code in (429, 503, 504) or isinstance(exc, TimeoutError):
        raise HTTPException(status_code=504 if isinstance(exc, TimeoutError) else code,
                            detail={"message": "Gemini request failed.", "provider_events": dict(events or {})}) from exc
    if "GEMINI_API_KEY" in str(exc):
        raise HTTPException(status_code=400, detail="GEMINI_API_KEY is missing or invalid.") from exc
    if isinstance(exc, ValueError):
        raise HTTPException(status_code=400, detail="Invalid request or policy data.") from exc
    raise HTTPException(status_code=500, detail={
        "message": "Could not complete the request.", "provider_events": dict(events or {})
    }) from exc


@app.get("/hr", response_class=HTMLResponse)
def hr_portal() -> HTMLResponse:
    """Public sign-in shell. Only the authenticated HR endpoints serve audit data."""
    return HTMLResponse((STATIC_DIR / "hr.html").read_text(encoding="utf-8"),
                        headers={"Cache-Control": "private, no-store", "X-Frame-Options": "DENY"})


@app.get("/")
def serve_index() -> Response:
    """Serve the single-page RECKON UI."""
    path = STATIC_DIR / "index.html"
    html = path.read_text(encoding="utf-8")
    # Only public model IDs belong in the page. Keep the labels in sync with routing.
    models = {
        "DUAL_BASE": config.DUAL_BASELINE_MODEL,
        "DUAL_LITE": config.DUAL_OPTIMIZED_MODEL,
        "SINGLE_BASE": config.BASELINE_MODEL,
        "SINGLE_LITE": config.LITE_MODEL,
        "SINGLE_STRONG": config.STRONG_MODEL,
    }
    for key, name in models.items():
        html = html.replace("{{" + key + "}}", escape(name))
    if getattr(app.state, "demo", False):
        notice = ('<div style="flex:none;text-align:center;padding:5px 8px;background:var(--amber-bg);'
                  'color:var(--amber);font-size:12px;font-weight:600">Local demo · Gemini responses '
                  'and embeddings simulated · Temporary policy and sessions</div>')
        marker = '<div class="app-shell">'
        html = html.replace(marker, marker + notice)
        html = html.replace("Live Dual Race", "Demo Dual Race").replace("live accuracy", "sample accuracy")
    html = html.replace("{{DEMO_ENABLED}}", str(auth.demos_enabled()).lower())
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    """Prevent browser 404 console noise for favicon requests."""
    return Response(status_code=204)


@app.post("/api/chat")
def chat(req: ChatRequest, request: Request, response: Response, user=Depends(auth.get_optional_user)) -> dict[str, Any]:
    """Answer an HR reimbursement query in single mode ('optimized' or 'baseline')."""
    clean_query = req.query.strip()
    if not clean_query:
        raise HTTPException(status_code=400, detail="Query must not be empty.")
    sid = require_employee(request, response, session_id_for(request, req.session_id), DB_PATH)

    events = Counter()
    try:
        if not quick_reply(clean_query):
            _ensure_kb_ready()
        result = answer_query(
            query=clean_query,
            session_id=sid,
            db_path=DB_PATH,
            mode=req.mode, events=events, document_available=POLICIES_PATH.exists(), legs=[x.model_dump() for x in req.legs] if req.legs else None,
        )
    except Exception as exc:  # noqa: BLE001
        risk_monitor.evaluate_and_record(DB_PATH, user, sid, "/api/chat", req.query, {})
        _raise_http_for_engine_error(exc, events)
        raise

    risk_monitor.evaluate_and_record(DB_PATH, user, sid, "/api/chat", req.query, result)
    return _format_chat_response(result)


@app.post("/api/chat/dual")
async def chat_dual(req: DualChatRequest, request: Request, response: Response, user=Depends(auth.get_optional_user)) -> dict[str, Any]:
    """Run both Baseline and RECKON Optimized concurrently on the exact same query."""
    clean_query = req.query.strip()
    if not clean_query:
        raise HTTPException(status_code=400, detail="Query must not be empty.")
    sid = require_employee(request, response, session_id_for(request, req.session_id), DB_PATH)

    async def audit(dual):
        await run_in_threadpool(risk_monitor.evaluate_and_record, DB_PATH, user, sid,
                                "/api/chat/dual", req.query, dual.get("optimized", {}))

    try:
        if not quick_reply(clean_query):
            _ensure_kb_ready()
        args = dict(document_available=POLICIES_PATH.exists(), allow_partial=req.allow_partial, local_fallback=req.local_fallback,
                    session_id=sid, db_path=DB_PATH, query=clean_query,
                    legs=[x.model_dump() for x in req.legs] if req.legs else None)
        # Snapshot storage must commit both rows before returning HTTP success.
        if req.stream and not getattr(app.state, "shared_storage", False):
            return StreamingResponse(_stream_dual(args, audit), media_type="application/x-ndjson",
                                     headers={**dict(response.headers), "X-Accel-Buffering": "no"})
        dual = await run_dual_chat(**args)
    except Exception as exc:  # noqa: BLE001
        await audit({})
        _raise_http_for_engine_error(exc)
        raise

    await audit(dual)
    return _dual_response(dual, dashboard=req.stream)


async def _stream_dual(args, audit):
    """Emit the first completed arm immediately, then the same final JSON as non-streaming."""
    first = asyncio.get_running_loop().create_future()

    def publish(arm):
        if not first.done():
            first.set_result(arm)

    async def monitored():
        result = {}
        try:
            result = await run_dual_chat(**args, on_first=publish)
            return result
        finally:
            await audit(result)

    task = asyncio.create_task(monitored())
    try:
        await asyncio.wait((first, task), return_when=asyncio.FIRST_COMPLETED)
        if first.done() and not task.done():
            yield json.dumps({"partial": _format_chat_response(first.result())}) + "\n"
        yield json.dumps(_dual_response(await task, dashboard=True)) + "\n"
    except Exception as exc:
        logger.warning("Dual stream failed (%s)", type(exc).__name__)
        yield json.dumps({"error": "Comparison interrupted. Please retry."}) + "\n"
    finally:
        if not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task


def _dual_response(dual, *, dashboard=False):
    finops.validate_pair(dual)
    baseline = _format_chat_response(dual["baseline"])
    optimized = _format_chat_response(dual["optimized"])
    if baseline["model_used"] == "local_fallback" or baseline.get("unavailable"):
        # A local recovery can be useful, but its overhead is not a Flash quote.
        target = regional.requested(dual["query"]) or regional.previous_language(baseline["answer"])
        notice = regional.pick(target,
            "बेसलाइन उपलब्ध नहीं है। खर्चों की तुलना नहीं की गई।",
            "ಬೇಸ್‌ಲೈನ್ ಲಭ್ಯವಿಲ್ಲ. ವೆಚ್ಚಗಳನ್ನು ಹೋಲಿಸಲಾಗಿಲ್ಲ.",
            "బేస్‌లైన్ అందుబాటులో లేదు. ఖర్చుల పోలిక చేయలేదు."
        ) if target else "Baseline unavailable — comparison skipped"
        optimized["savings_pct"] = None
        baseline.update(unavailable=True, status="baseline_unavailable",
                        answer=notice + "\n\n" + baseline["answer"],
                        local_cost_inr=baseline.get("total_turn_cost_inr"),
                        total_turn_cost_inr=None, savings_pct=None)
        projection = dual.get("outage_projection")
        if projection:
            baseline["outage_projection"] = projection
            diff = projection["estimated_difference_inr"]
            if target:
                baseline["answer"] += regional.estimate(target, projection)
            else:
                direction = "less" if diff >= 0 else "more"
                baseline["answer"] += (
                    f"\n\n**Estimate only · {projection['model']}**  \n"
                    f"Full prompt with the same answer length: ₹{projection['estimated_cost_inr']:.4f}. "
                    f"RECKON cost ₹{projection['reckon_cost_inr']:.4f} (₹{abs(diff):.4f} {direction} than the estimate). "
                    "No estimated savings are added to the ledger.")
        if dashboard:
            # The dashboard treats a present breakdown as a completed comparison arm.
            # Retain the actual overhead in stages and the persisted usage ledger.
            baseline["cost_breakdown_inr"] = None
    return {
        "query": dual["query"],
        "session_id": dual["session_id"],
        "baseline": baseline,
        "optimized": optimized,
        "delta_inr": dual["delta_inr"], "savings_inr": dual["delta_inr"],
        "delta_latency_ms": dual["delta_latency_ms"],
        "savings_pct": dual["savings_pct"],
    }


def _build_mode_ledger_summary(conn, mode: str, scope: tuple[str, ...], *, matched_only=False) -> dict[str, Any]:
    session_filter = "AND session_id IN (?, ?, ?)" if scope else ""
    if matched_only:
        # Match by race, never by adjacent rows or total counts. The outer scope
        # already limits the employee; bind the partner to their other arm too.
        session_filter += """ AND race_id IS NOT NULL AND EXISTS (
            SELECT 1 FROM cost_ledger peer
            WHERE peer.session_id = ? AND peer.mode != cost_ledger.mode
              AND peer.race_id = cost_ledger.race_id)"""
        scope = (*scope, scope[2 if mode == "baseline" else 1])
    # Aggregate integer 10^-8 INR units so small context and ingestion charges
    # survive aggregation and match the precision of the per-turn amounts.
    stage_sums = ", ".join(
        f"COALESCE(SUM(CAST(ROUND({k} * 100000000) AS INTEGER)), 0) AS {k}"
        for k in STAGE_KEYS
    )
    row = conn.execute(
        f"""
        SELECT
            COUNT(*) AS turn_count,
            CASE WHEN COUNT(context_tokens) = COUNT(*) THEN SUM(context_tokens) END AS context_tokens,
            COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms,
            COALESCE(SUM(cache_hit), 0) AS cache_hits,
            {stage_sums}
        FROM cost_ledger
        WHERE mode = ? {session_filter}
        """,
        (mode, *scope),
    ).fetchone()

    total = sum(row[k] for k in STAGE_KEYS) / 100_000_000
    summary: dict[str, Any] = {
        "turn_count": int(row["turn_count"]),
        "context_tokens": row["context_tokens"],
        "total_cost_inr": total,
        "avg_cost_inr": round(total / row["turn_count"], 8) if row["turn_count"] else 0.0,
        "avg_latency_ms": round(float(row["avg_latency_ms"]), 2),
        "stage_totals": {k: row[k] / 100_000_000 for k in STAGE_KEYS},
    }
    if mode == "optimized":
        summary["cache_hits"] = int(row["cache_hits"])
    return summary


@app.get("/api/ledger")
def get_ledger(
    request: Request, response: Response, limit: int = 20, session_id: str | None = None
) -> dict[str, Any]:
    """A scoped query includes this employee's single and paired modes only."""
    sid = session_id_for(request, session_id)
    if sid is None:
        require_admin(request)
        scope = ()
    else:
        require_employee(request, response, sid, DB_PATH)
        scope = session_namespaces(sid)

    where = "WHERE session_id IN (?, ?, ?)" if scope else ""
    with contextlib.closing(get_connection(DB_PATH)) as conn:
        init_engine_tables(conn)
        conn.execute("BEGIN")  # Keep all totals consistent while other turns finish.
        recent_rows = conn.execute(
            f"""
            SELECT id, session_id, mode, query_text, model_used, cache_hit,
                   prompt_tokens, completion_tokens, embed_tokens, context_tokens,
                   stage_01_ingestion, stage_02_embeddings, stage_03_vectordb,
                   stage_04_retrieval, stage_05_reranking, stage_06_context,
                   stage_07_llm, stage_08_infra, total_cost_inr,
                   baseline_equivalent_cost_inr, savings_pct, latency_ms, created_at
            FROM cost_ledger {where}
            ORDER BY id DESC
            LIMIT ?
            """,
            (*scope, max(1, min(limit, 200))),
        ).fetchall()

        agg = conn.execute(
            f"""
            SELECT
                COUNT(*) AS total_turns,
                COALESCE(SUM(CASE WHEN mode = 'optimized' THEN 1 ELSE 0 END), 0) AS optimized_turns,
                COALESCE(SUM(CASE WHEN mode = 'baseline' THEN 1 ELSE 0 END), 0) AS baseline_turns,
                COALESCE(AVG(CASE WHEN mode = 'optimized' THEN total_cost_inr END), 0.0) AS avg_optimized_cost_inr,
                COALESCE(AVG(CASE WHEN mode = 'baseline' THEN total_cost_inr END), 0.0) AS avg_baseline_cost_inr,
                COUNT(DISTINCT race_id) AS races,
                COUNT(race_id) AS paired_rows,
                COALESCE(SUM(CASE WHEN mode = 'optimized' AND cache_hit = 1 THEN 1 ELSE 0 END), 0) AS opt_cache_hits
            FROM cost_ledger {where}
            """,
            scope,
        ).fetchone()

        # Single-mode history retains its existing all-spend view. For pure Dual
        # Race sessions, count only matched pairs in the comparison, even after outages.
        matched_only = bool(scope and not conn.execute(
            "SELECT 1 FROM cost_ledger WHERE session_id=? LIMIT 1", (scope[0],)
        ).fetchone())
        baseline_ledger = _build_mode_ledger_summary(conn, "baseline", scope, matched_only=matched_only)
        optimized_ledger = _build_mode_ledger_summary(conn, "optimized", scope, matched_only=matched_only)
        comparison_rows = baseline_ledger["turn_count"] + optimized_ledger["turn_count"]
        if matched_only and not comparison_rows:
            # With no comparable pairs, still display actual RECKON spend. Never
            # subtract these unpaired costs from a later successful comparison.
            optimized_ledger = _build_mode_ledger_summary(conn, "optimized", scope)

    total_turns = int(agg["total_turns"])
    optimized_turns = int(agg["optimized_turns"])
    baseline_turns = int(agg["baseline_turns"])
    # Equal counts alone can mix unrelated standalone queries or two failed races.
    comparable = bool(total_turns and agg["paired_rows"] == total_turns == 2 * agg["races"]
                      and baseline_turns == optimized_turns)
    if matched_only:
        comparable = bool(baseline_ledger["turn_count"] and
                          baseline_ledger["turn_count"] == optimized_ledger["turn_count"])
    cache_hit_rate_pct = (
        round((int(agg["opt_cache_hits"]) / optimized_turns) * 100.0, 2)
        if optimized_turns > 0
        else 0.0
    )

    dual_base_total = baseline_ledger["total_cost_inr"]
    dual_opt_total = optimized_ledger["total_cost_inr"]
    if dual_base_total > 0 and comparable:
        dual_net_saved = round(dual_base_total - dual_opt_total, 8)
        dual_savings_pct = round((dual_net_saved / dual_base_total) * 100.0, 2)
    else:
        dual_net_saved = dual_savings_pct = None

    return {
        "recent_turns": [dict(r) for r in recent_rows],
        "summary": {
            "total_turns": total_turns,
            "optimized_turns": optimized_turns,
            "baseline_turns": baseline_turns,
            "avg_optimized_cost_inr": round(float(agg["avg_optimized_cost_inr"]), 8),
            "avg_baseline_cost_inr": round(float(agg["avg_baseline_cost_inr"]), 8),
            "total_saved_inr": dual_net_saved,
            "overall_savings_pct": dual_savings_pct,
            "cache_hit_rate_pct": cache_hit_rate_pct,
        },
        "dual_summary": {
            "comparable": comparable,
            "excluded_rows": total_turns - comparison_rows,
            "baseline_ledger": baseline_ledger,
            "optimized_ledger": optimized_ledger,
            "net_saved_inr": dual_net_saved,
            "overall_savings_pct": dual_savings_pct,
        },
    }


@app.post("/api/reset")
def reset_session(req: ResetRequest, request: Request, response: Response) -> dict[str, Any]:
    """Reset active session namespaces or wipe all telemetry/cache tables while keeping KB chunks."""
    sid = session_id_for(request, req.session_id)
    if req.reset_all or req.clear_cache:
        require_admin(request)
    else:
        require_employee(request, response, sid, DB_PATH)
    return reset_session_or_all(
        session_id=sid,
        db_path=DB_PATH,
        reset_session_data=req.reset_session_data,
        reset_all=req.reset_all,
        clear_cache=req.clear_cache,
    )


@app.post("/api/policies/pdf-preview", dependencies=[Depends(require_admin)])
async def preview_policy_pdf(request: Request) -> dict[str, str]:
    """Return editable Markdown only. Publishing still requires the upload endpoint."""
    if request.headers.get("content-type", "").split(";")[0].lower() != "application/pdf":
        raise HTTPException(415, "Expected a PDF.")
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_PDF_BYTES:
            raise HTTPException(413, "PDF exceeds 2 MB.")
        data.extend(chunk)
    sections = parse_policy_sections(POLICIES_PATH.read_text(encoding="utf-8"))
    try:
        draft = await run_in_threadpool(draft_from_pdf, bytes(data), [s["topic"] for s in sections])
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"content": draft}


@app.post("/api/policies/upload", dependencies=[Depends(require_admin)])
def upload_policies(req: PolicyUploadRequest) -> dict[str, Any]:
    """Upload updated markdown policies, delta-re-embed changed sections, and evict stale cache."""
    markdown_text = req.content.strip()
    if not markdown_text:
        raise HTTPException(status_code=400, detail="Policy markdown content must not be empty.")
    sections = parse_policy_sections(markdown_text)
    if not sections:
        raise HTTPException(
            status_code=400,
            detail="Policy markdown must contain at least one '## <Section Title>' heading.",
        )

    try:
        global _kb_ready
        with _kb_lock:
            _kb_ready = None
            POLICIES_PATH.parent.mkdir(parents=True, exist_ok=True)
            ensure_engine_tables(DB_PATH)
            # A failed embedding request must leave the active markdown intact.
            # Stage beside the destination so the final rename is atomic.
            with tempfile.TemporaryDirectory(dir=POLICIES_PATH.parent) as directory:
                staged = Path(directory) / "policies.md"
                staged.write_text(markdown_text + "\n", encoding="utf-8")
                summary = ingest_policies(policies_path=staged, db_path=DB_PATH, publish_to=POLICIES_PATH)
            close_policy_reader(DB_PATH)
            evicted = summary["stale_cache_evicted"]
            _kb_ready = _kb_stamp()
    except Exception as exc:  # noqa: BLE001
        _raise_http_for_engine_error(exc)
        raise

    return {
        "status": "updated",
        "filename": req.filename,
        "ingestion": summary,
        "policy_version_id": summary["policy_version_id"],
        "stale_cache_evicted": evicted,
    }

# Keep test traffic in an isolated process with its own WAL database and loopback port.
_benchmark_lock = threading.Lock()


@app.post("/api/benchmarks/live", dependencies=[Depends(require_admin)])
def live_benchmark() -> dict[str, Any]:
    """Run the fixed evaluation and load profiles. Never accept a target URL or command."""
    if not config.GEMINI_API_KEY:
        raise HTTPException(503, "Configure GEMINI_API_KEY on the server and restart. No requests sent.")
    if not _benchmark_lock.acquire(blocking=False):
        raise HTTPException(409, "A benchmark is already running.")
    try:
        result = subprocess.run(
            [sys.executable, "-m", "tests.performance", "--live"],
            cwd=config.ROOT_DIR, capture_output=True, text=True, timeout=600, check=True,
        )
        report = json.loads(result.stdout)
        if report.get("source") != "live Gemini" or not report.get("accuracy") or not report.get("loads"):
            raise ValueError("Unexpected benchmark source")
        return report
    except subprocess.TimeoutExpired:
        raise HTTPException(504, "Benchmark timed out. Some Gemini calls may have completed.") from None
    except (OSError, ValueError, subprocess.CalledProcessError):
        raise HTTPException(502, "Benchmark failed. Check model access, quotas and server setup.") from None
    finally:
        _benchmark_lock.release()

@app.get("/api/admin/cache", dependencies=[Depends(require_admin)])
def cache_metrics():
    ensure_engine_tables(DB_PATH)
    with contextlib.closing(get_connection(DB_PATH)) as conn, conn:
        return policy_store.metrics(conn)


@app.get("/api/policies/versions", dependencies=[Depends(require_admin)])
def versions():
    _ensure_kb_ready()
    with contextlib.closing(get_connection(DB_PATH)) as conn:
        return [dict(row) for row in conn.execute(
            "SELECT policy_version_id,sha256,created_at,active FROM policy_versions ORDER BY rowid DESC")]


@app.post("/api/policies/{version_id}/rollback", dependencies=[Depends(require_admin)])
def rollback(version_id: str):
    global _kb_ready
    with _kb_lock:
        ensure_engine_tables(DB_PATH)
        _kb_ready = None
        try:
            with contextlib.closing(get_connection(DB_PATH)) as conn, conn:
                conn.execute("BEGIN IMMEDIATE")
                markdown, removed = policy_store.restore(conn, version_id)
                with tempfile.TemporaryDirectory(dir=POLICIES_PATH.parent) as directory:
                    staged = Path(directory) / "policies.md"
                    staged.write_text(markdown, encoding="utf-8")
                    policy_store.publish(conn, staged, POLICIES_PATH)
        except KeyError:
            raise HTTPException(404, "Unknown policy version") from None
        close_policy_reader(DB_PATH)
        _kb_ready = _kb_stamp()
        return dict(status="restored", policy_version_id=version_id, stale_cache_evicted=removed)
