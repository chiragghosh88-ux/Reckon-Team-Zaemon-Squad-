"""HR-only notification inbox, searchable evidence, and review workflow."""
import csv
from datetime import date
from io import StringIO
import json
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

if __package__:
    from .auth import require_hr_admin
    from .compliance_store import database, utcnow
    from .risk_monitor import digest, LEVELS
else:
    from auth import require_hr_admin
    from compliance_store import database, utcnow
    from risk_monitor import digest, LEVELS

router = APIRouter(prefix="/api/hr", dependencies=[Depends(require_hr_admin)])


def unread(db):
    return db.execute("SELECT COUNT(*) FROM hr_notifications WHERE is_read=0").fetchone()[0]


@router.get("/notifications")
def notifications(unread_only: bool = False, after_id: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=200)):
    order = "ASC" if after_id else "DESC"
    with database() as db:
        items = [dict(row) for row in db.execute(f"""SELECT * FROM hr_notifications
            WHERE id>? AND (?=0 OR is_read=0) ORDER BY id {order} LIMIT ?""", (after_id, unread_only, limit))]
        return dict(items=items, latest_id=max((r["id"] for r in items), default=after_id),
                    unread_count=unread(db))


@router.get("/notifications/summary")
def summary(request: Request):
    with database() as db:
        row = db.execute("""SELECT COUNT(*) FILTER(WHERE severity='CRITICAL' AND review_status='OPEN'),
            COUNT(*) FILTER(WHERE severity='HIGH' AND review_status='OPEN'),
            COUNT(*) FILTER(WHERE created_at>=? AND severity!='NONE') FROM policy_audit_logs""",
                         (utcnow()[:10],)).fetchone()
        top = db.execute("""SELECT employee_name,emp_code,department,COUNT(*) AS flag_count,
            MAX(CASE severity WHEN 'CRITICAL' THEN 4 WHEN 'HIGH' THEN 3 WHEN 'MEDIUM' THEN 2 ELSE 1 END) AS tier
            FROM policy_audit_logs WHERE severity!='NONE' AND emp_code!='ANON'
            GROUP BY emp_code,employee_name,department ORDER BY flag_count DESC,tier DESC LIMIT 10""")
        return dict(temporary_storage=getattr(request.app.state, "temporary_storage", False),
                    unread_count=unread(db), critical_open_count=row[0], high_open_count=row[1],
                    flagged_today=row[2], top_employees=[dict(employee_name=r[0], emp_code=r[1], department=r[2],
                    flag_count=r[3], max_severity=LEVELS[r[4]]) for r in top])


@router.patch("/notifications/{notif_id}/read")
def mark_read(notif_id: int):
    with database(write=True) as db:
        if not db.execute("""UPDATE hr_notifications SET is_read=1,read_at=COALESCE(read_at,?)
                             WHERE id=?""", (utcnow(), notif_id)).rowcount:
            raise HTTPException(404, "Notification not found.")
        return {"unread_count": unread(db)}


@router.post("/notifications/read-all")
def read_all():
    with database(write=True) as db:
        db.execute("UPDATE hr_notifications SET is_read=1,read_at=? WHERE is_read=0", (utcnow(),))
    return {"unread_count": 0}


def filters(employee: str = "", severity: str = "", category: str = "", status: str = "",
            q: str = "", from_date: date | None = None, to_date: date | None = None):
    parts, params = [], []
    for column, value in (("severity", severity), ("review_status", status)):
        if value:
            parts.append(column+"=?")
            params.append(value.upper())
    if employee:
        parts.append("(instr(lower(employee_name),lower(?)) OR instr(lower(emp_code),lower(?)))")
        params.extend([employee, employee])
    if category:
        parts.append("EXISTS(SELECT 1 FROM json_each(risk_categories) WHERE value=?)")
        params.append(category.upper())
    if q:
        parts.append("(instr(lower(raw_query),lower(?)) OR instr(lower(response_excerpt),lower(?)))")
        params.extend([q, q])
    if from_date:
        parts.append("created_at>=?")
        params.append(from_date.isoformat())
    if to_date:
        parts.append("created_at<=?")
        params.append(to_date.isoformat()+"T23:59:59.999999+00:00")
    return (" WHERE "+" AND ".join(parts) if parts else ""), params


def decode(row):
    result = dict(row)
    for key in ("risk_categories", "matched_rules"):
        try:
            result[key] = json.loads(result[key])
        except (ValueError, TypeError):
            result[key] = []
    return result


@router.get("/audit-logs")
def logs(page: int = Query(1, ge=1, le=10000000), limit: int = Query(25, ge=1, le=200),
         selection=Depends(filters)):
    clause, args = selection
    with database() as db:
        total = db.execute("SELECT COUNT(*) FROM policy_audit_logs"+clause, args).fetchone()[0]
        rows = db.execute("SELECT * FROM policy_audit_logs"+clause+" ORDER BY id DESC LIMIT ? OFFSET ?",
                          [*args, limit, (page-1)*limit])
        return dict(items=[decode(r) for r in rows], total=total, page=page, limit=limit)


def csv_rows(selection):
    clause, args = selection
    buf = StringIO()
    writer = csv.writer(buf)

    def line(fields):
        buf.seek(0)
        buf.truncate()
        writer.writerow("'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@", "\t", "\r", "\n"))
                        else v for v in fields)
        return buf.getvalue()

    with database() as db:
        cursor = db.execute("SELECT * FROM policy_audit_logs"+clause+" ORDER BY id DESC", args)
        yield line(col[0] for col in cursor.description)
        for row in cursor:
            yield line(row)


@router.get("/audit-logs/export.csv")
def export_csv(selection=Depends(filters)):
    return StreamingResponse(csv_rows(selection), media_type="text/csv",
                             headers={"Content-Disposition": 'attachment; filename="reckon-audit.csv"'})


@router.get("/audit-logs/{log_id}")
def detail(log_id: int):
    with database() as db:
        row = db.execute("SELECT * FROM policy_audit_logs WHERE id=?", (log_id,)).fetchone()
        if not row:
            raise HTTPException(404, "Trace not found.")
        prev = db.execute("SELECT integrity_hash FROM policy_audit_logs WHERE id<? ORDER BY id DESC LIMIT 1",
                          (log_id,)).fetchone()
        valid = row["prev_hash"] == (prev[0] if prev else "GENESIS") and digest(row) == row["integrity_hash"]
        recent = db.execute("""SELECT id,created_at,severity,risk_score,raw_query FROM policy_audit_logs
            WHERE emp_code=? AND (?!='ANON' OR session_id=?) AND severity!='NONE' AND id!=?
            ORDER BY id DESC LIMIT 5""", (row["emp_code"], row["emp_code"], row["session_id"], log_id))
        history = db.execute("SELECT * FROM hr_review_history WHERE audit_log_id=? ORDER BY id DESC", (log_id,))
        return dict(decode(row), integrity_valid=valid, employee_recent_flags=[dict(r) for r in recent],
                    review_history=[dict(r) for r in history])


class Review(BaseModel):
    review_status: Literal["OPEN", "UNDER_REVIEW", "ESCALATED", "CLEARED"]
    hr_notes: str | None = Field(None, max_length=10000)


@router.patch("/audit-logs/{log_id}/review")
def review(log_id: int, data: Review, user=Depends(require_hr_admin)):
    values = (data.review_status, user["email"], utcnow(), data.hr_notes, log_id)
    with database(write=True) as db:
        if not db.execute("""UPDATE policy_audit_logs SET review_status=?,reviewed_by=?,reviewed_at=?,hr_notes=?
                             WHERE id=?""", values).rowcount:
            raise HTTPException(404, "Trace not found.")
        db.execute("""INSERT INTO hr_review_history(review_status,reviewed_by,reviewed_at,hr_notes,audit_log_id)
                      VALUES(?,?,?,?,?)""", values)
    return detail(log_id)


@router.get("/integrity/verify")
def verify():
    previous = "GENESIS"
    broken = None
    total = 0
    with database() as db:
        for row in db.execute("SELECT * FROM policy_audit_logs ORDER BY id"):
            total += 1
            if broken is None and (row["prev_hash"] != previous or row["integrity_hash"] != digest(row)):
                broken = row["id"]
            previous = row["integrity_hash"]
    return dict(valid=broken is None, total_records=total, broken_at_id=broken)
