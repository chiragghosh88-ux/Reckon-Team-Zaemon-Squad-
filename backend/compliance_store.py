"""Compliance records share RECKON's WAL database and private preview snapshots."""
from contextlib import closing, contextmanager
from datetime import datetime, timezone

if __package__:
    from .ingest import get_connection
else:
    from ingest import get_connection


def utcnow():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


@contextmanager
def database(path=None, *, write=False):
    if path is None:
        if __package__:
            from . import main
        else:
            import main
        path = main.DB_PATH
    with closing(get_connection(path)) as db, db:
        db.execute("PRAGMA foreign_keys=ON")
        if write:
            db.execute("BEGIN IMMEDIATE")
        yield db


SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
 id INTEGER PRIMARY KEY, emp_code TEXT UNIQUE, full_name TEXT NOT NULL,
 email TEXT NOT NULL COLLATE NOCASE UNIQUE, department TEXT, role TEXT NOT NULL
 CHECK(role IN ('employee','hr_admin')), password_hash TEXT, is_active INTEGER DEFAULT 1 NOT NULL,
 created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS policy_audit_logs (
 id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, user_id INTEGER REFERENCES users(id),
 employee_name TEXT NOT NULL, emp_code TEXT NOT NULL, department TEXT, session_id TEXT NOT NULL,
 conversation_id TEXT NOT NULL, endpoint TEXT NOT NULL CHECK(endpoint IN ('/api/chat','/api/chat/dual')),
 raw_query TEXT NOT NULL, response_excerpt TEXT NOT NULL, risk_score INTEGER CHECK(risk_score BETWEEN 0 AND 100),
 severity TEXT CHECK(severity IN ('NONE','LOW','MEDIUM','HIGH','CRITICAL')),
 risk_categories TEXT NOT NULL, matched_rules TEXT NOT NULL, amount_requested_inr REAL,
 policy_cap_inr REAL, excess_amount_inr REAL, action_taken TEXT NOT NULL
 CHECK(action_taken IN ('ALLOWED','FLAGGED_LOGGED','BLOCKED_FAIL_CLOSED','AUTO_ESCALATED')),
 review_status TEXT DEFAULT 'OPEN' CHECK(review_status IN ('OPEN','UNDER_REVIEW','CLEARED','ESCALATED')),
 reviewed_by TEXT, reviewed_at TEXT, hr_notes TEXT, prev_hash TEXT NOT NULL, integrity_hash TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS hr_notifications (
 id INTEGER PRIMARY KEY AUTOINCREMENT, audit_log_id INTEGER NOT NULL UNIQUE REFERENCES policy_audit_logs(id),
 severity TEXT CHECK(severity IN ('LOW','MEDIUM','HIGH','CRITICAL')), title TEXT, message TEXT,
 employee_name TEXT, emp_code TEXT, department TEXT, is_read INTEGER NOT NULL DEFAULT 0,
 read_at TEXT, delivery_status TEXT NOT NULL DEFAULT 'IN_APP_ONLY'
 CHECK(delivery_status IN ('IN_APP_ONLY','WEBHOOK_SENT','WEBHOOK_FAILED','EMAIL_SENT','EMAIL_FAILED')),
 created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS hr_review_history (
 id INTEGER PRIMARY KEY AUTOINCREMENT, audit_log_id INTEGER NOT NULL REFERENCES policy_audit_logs(id),
 review_status TEXT NOT NULL, reviewed_by TEXT NOT NULL, reviewed_at TEXT NOT NULL, hr_notes TEXT
);
CREATE INDEX IF NOT EXISTS audit_created ON policy_audit_logs(created_at DESC);
CREATE INDEX IF NOT EXISTS audit_queue ON policy_audit_logs(severity,review_status);
CREATE INDEX IF NOT EXISTS audit_employee ON policy_audit_logs(emp_code);
CREATE INDEX IF NOT EXISTS audit_session ON policy_audit_logs(session_id, created_at);
CREATE INDEX IF NOT EXISTS alert_unread ON hr_notifications(is_read,id DESC);
"""
