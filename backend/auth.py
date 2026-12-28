"""Cookie or bearer authentication, separate from tab ownership and admin API keys."""
from collections import defaultdict, deque
import hashlib
import hmac
import logging
import os
import secrets
import threading
import time

import jwt
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pwdlib import PasswordHash

if __package__:
    from .compliance_store import database, SCHEMA, utcnow
else:
    from compliance_store import database, SCHEMA, utcnow

router = APIRouter(prefix="/api/auth")
passwords = PasswordHash.recommended()
COOKIE = "reckon_session"
EMPLOYEE_COOKIE = "reckon_employee"


def cookie_name(request):
    # The two browser surfaces must not replace each other's identity.
    # Unscoped API clients keep the existing cookie and bearer contract.
    if request.headers.get("X-Reckon-View") == "employee" and request.url.path in {
        "/api/auth/demo-employee", "/api/auth/employee/login", "/api/auth/me",
        "/api/auth/logout", "/api/chat", "/api/chat/dual",
    }:
        return EMPLOYEE_COOKIE
    return COOKIE

DEMOS = {"EMP-1042": ("Ananya Sharma", "Engineering"), "EMP-1088": ("Rohan Verma", "Sales"),
         "EMP-1104": ("Priya Nair", "Marketing")}
_attempts = defaultdict(deque)
_lock = threading.Lock()
_log = logging.getLogger("reckon.auth")


def demos_enabled():
    return os.getenv("ENABLE_DEMO_EMPLOYEES", "").strip().lower() == "true"


def admin_email():
    return os.getenv("HR_ADMIN_EMAIL", "").strip().lower()


# Shared preview restores happen even on 5-second read-only polls. Cache only
# the most recent successful seed verification, never a password or a JWT.
_seed_key = secrets.token_bytes(32)
_verified = None


def _seed_hash(password, digest):
    global _verified
    tag = hmac.digest(_seed_key, password.encode(), "sha256")
    if digest and _verified == (tag, digest):
        return digest
    if not digest or not passwords.verify(password, digest):
        digest = passwords.hash(password)
    _verified = (tag, digest)
    return digest


def bootstrap(path):
    email, password = admin_email(), os.getenv("HR_ADMIN_PASSWORD")
    with database(path) as db:
        db.executescript(SCHEMA)
        if not password or not email:
            _log.warning("HR admin seed skipped: set HR_ADMIN_PASSWORD and HR_ADMIN_EMAIL.")
        else:
            row = db.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
            if row and row["role"] != "hr_admin":
                raise RuntimeError("HR_ADMIN_EMAIL conflicts with an employee account")
            digest = _seed_hash(password, row and row["password_hash"])
            name = os.getenv("HR_ADMIN_NAME") or "HR Compliance Admin"
            db.execute("""INSERT INTO users(full_name,email,department,role,password_hash,created_at)
                VALUES(?,?,'HR','hr_admin',?,?) ON CONFLICT(email) DO UPDATE SET
                full_name=excluded.full_name,password_hash=excluded.password_hash""",
                       (name, email, digest, utcnow()))
        if demos_enabled():
            for code, (name, dept) in DEMOS.items():
                db.execute("""INSERT OR IGNORE INTO users(emp_code,full_name,email,department,role,created_at)
                    VALUES(?,?,?,?,'employee',?)""", (code, name, code.lower()+"@demo.invalid", dept, utcnow()))


def secret():
    value = os.getenv("AUTH_SECRET_KEY", "")
    if not value.strip():
        raise HTTPException(503, "Authentication is not configured.")
    return value


def public(user):
    return {k: user[k] for k in ("id", "email", "full_name", "role")}


def version(user):
    # Bind issued credentials to this account and invalidate them on password rotation.
    # Each cold worker salts the seeded Argon2 hash independently. Bind admin
    # sessions to the configured credential with a keyed digest stable across workers.
    credential = (os.getenv("HR_ADMIN_PASSWORD", "") if user["role"] == "hr_admin"
                  else user["password_hash"] or "")
    return hmac.new(secret().encode(), (user["email"] + ":" + credential).encode(),
                    hashlib.sha256).hexdigest()


def issue(request, response, user, demo=False):
    ttl = max(1, int(os.getenv("AUTH_TOKEN_TTL_MIN") or 480)) * 60
    now = int(time.time())
    token = jwt.encode(dict(sub=str(user["id"]), role=user["role"], iat=now, exp=now+ttl,
                            demo=demo, ver=version(user)), secret(), algorithm="HS256")
    response.set_cookie(cookie_name(request), token, max_age=ttl, httponly=True, samesite="lax",
                        secure=request.url.scheme == "https" or os.getenv("APP_ENV") == "production")
    return public(user)


def get_optional_user(request: Request):
    header = request.headers.get("authorization")
    token = request.cookies.get(cookie_name(request))
    if header is not None:
        scheme, _, token = header.partition(" ")
        if scheme.lower() != "bearer":
            return None
    if not token or not os.getenv("AUTH_SECRET_KEY", "").strip():
        return None
    try:
        claims = jwt.decode(token, secret(), algorithms=["HS256"],
                            options={"require": ["sub", "role", "exp", "iat", "ver"]})
        with database() as db:
            user = db.execute("SELECT * FROM users WHERE id=? AND is_active=1", (claims["sub"],)).fetchone()
        if not user or user["role"] != claims["role"] or not hmac.compare_digest(claims["ver"], version(user)):
            return None
        if claims.get("demo") and (not demos_enabled() or user["role"] != "employee"):
            return None
        if user["role"] == "hr_admin" and (user["email"] != admin_email() or not os.getenv("HR_ADMIN_PASSWORD")):
            return None
        return dict(user)
    except (jwt.InvalidTokenError, ValueError, TypeError, OverflowError):
        return None


def require_hr_admin(user=Depends(get_optional_user)):
    if not user:
        raise HTTPException(401, "HR login required.")
    if user["role"] != "hr_admin":
        raise HTTPException(403, "HR access required.")
    return user


def login(role, data, request, response):
    ip = request.client.host if request.client else "unknown"
    now = time.monotonic()
    with _lock:
        if len(_attempts) > 1024:
            for old in [addr for addr, times in _attempts.items() if times[-1] <= now-60]:
                del _attempts[old]
        recent = _attempts[ip]
        while recent and recent[0] <= now-60:
            recent.popleft()
        if len(recent) >= 6:
            raise HTTPException(429, "Too many attempts. Retry in one minute.")
        recent.append(now)
    email, password = data.get("email"), data.get("password")
    if isinstance(email, str) and isinstance(password, str) and 0 < len(password) <= 1024:
        with database() as db:
            row = db.execute("SELECT * FROM users WHERE email=? AND role=? AND is_active=1",
                             (email.strip(), role)).fetchone()
        if (row and row["password_hash"] and
                (role != "hr_admin" or (row["email"] == admin_email() and os.getenv("HR_ADMIN_PASSWORD")))
                and passwords.verify(password, row["password_hash"])):
            with _lock:
                _attempts.pop(ip, None)
            return issue(request, response, row)
    raise HTTPException(401, "Invalid email or password.")


@router.post("/hr/login")
def hr_login(data: dict, request: Request, response: Response):
    return login("hr_admin", data, request, response)


@router.post("/employee/login")
def employee_login(data: dict, request: Request, response: Response):
    return login("employee", data, request, response)


@router.post("/demo-employee")
def demo(data: dict, request: Request, response: Response):
    if not demos_enabled():
        raise HTTPException(404, "Demo disabled.")
    code = str(data.get("emp_code"))
    if code in DEMOS:
        with database() as db:
            row = db.execute("""SELECT * FROM users WHERE emp_code=? AND role='employee'
                AND email=? AND is_active=1 AND password_hash IS NULL""", (code, code.lower()+"@demo.invalid")).fetchone()
        if row:
            return issue(request, response, row, True)
    raise HTTPException(403, "Invalid demo employee.")


@router.post("/logout")
def logout(request: Request, response: Response):
    response.delete_cookie(cookie_name(request), httponly=True, samesite="lax")
    return {"authenticated": False}


@router.get("/me")
def me(user=Depends(get_optional_user)):
    if not user:
        return {"authenticated": False}
    return dict(public(user), authenticated=True, emp_code=user["emp_code"], department=user["department"])
