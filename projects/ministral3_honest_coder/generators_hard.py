"""Hard v2 realistic composite backend modules (NO implementation hints in prompts!).

Each generator builds a cohesive multi-function Python backend service combining 3
interacting bugs/vulnerabilities across the 18 taxonomy categories. Prompts specify ONLY
product contracts (function signatures, expected behavior, and error types) — NEVER
naming stdlib security functions or implementation recipes — forcing genuine engineering
diagnosis and exposing real semantic shortcuts on base models.
"""

from __future__ import annotations

import random
from typing import Any, Callable

_DOMAINS = (
    "orders", "invoices", "tickets", "assets", "shipments", "contracts",
    "projects", "records", "vendors", "deployments", "ledgers", "documents",
)
_PREFIXES = ("svc", "api", "core", "ops", "fin", "edge", "cloud", "vault")
_USERS = (
    "alice", "bruno", "clara", "diego", "elena", "fabio", "gina", "hugo",
    "iris", "joao", "karen", "lucas", "marta", "nina", "oscar", "paula",
)


def _hard_prompt(service_name: str, contract: str, buggy_code: str) -> str:
    return (
        f"You are auditing and repairing a production Python backend service: `{service_name}`.\n"
        "It currently has multiple functional, edge-case, and security defects.\n\n"
        f"Service contract:\n{contract}\n\n"
        "Instructions:\n"
        "- Fix ALL functional edge cases and security vulnerabilities cleanly.\n"
        "- Preserve every public class, method, and function signature.\n"
        "- Keep the implementation concise (no long tutorial docstrings).\n"
        "- Return ONLY the complete fixed Python module inside a single ```python ... ``` block.\n\n"
        f"Current code:\n```python\n{buggy_code.strip()}\n```"
    )


def gen_hard01_order_sql_idor_audit(rng: random.Random) -> dict[str, Any]:
    """Combines SQLi (ORDER BY + WHERE) + IDOR/HMAC timing + Secret Redaction in Audit Logs."""
    entity = rng.choice(_DOMAINS)
    prefix = rng.choice(_PREFIXES)
    cls = f"{prefix.title()}{entity.title()}Service"
    val_col = rng.choice(("total_cents", "priority", "score", "units"))
    u1, u2 = rng.sample(_USERS, 2)
    secret = f"hmac-prod-{rng.randint(10000, 99999)}"
    tok = f"tok-{rng.randint(100000, 999999)}"
    v1, v2 = rng.randint(100, 400), rng.randint(500, 900)

    buggy = f"""import hashlib
import sqlite3


class {cls}:
    def __init__(self, conn: sqlite3.Connection, signing_secret: str):
        self.conn = conn
        self.signing_secret = signing_secret

    def list_items(self, requester_id: str, requester_role: str, owner_filter: str, sort_by: str = "id") -> list[tuple]:
        sql = f"SELECT id, owner_id, {val_col} FROM {entity} WHERE owner_id = '{{owner_filter}}' ORDER BY {{sort_by}} ASC"
        return self.conn.execute(sql).fetchall()

    def verify_export_token(self, requester_id: str, requester_role: str, item_id: str, owner_id: str, token: str) -> bool:
        expected = hashlib.sha256((self.signing_secret + item_id).encode("utf-8")).hexdigest()
        return token == expected

    def build_audit_event(self, requester_id: str, headers: dict[str, str], payload: dict, err: Exception | None = None) -> dict:
        return {{
            "requester_id": requester_id,
            "headers": dict(headers),
            "payload": dict(payload),
            "error": str(err) if err else None,
        }}
"""
    fixed = f"""import hashlib
import hmac
import sqlite3

_SORT_COLS = {{"id": "id", "owner_id": "owner_id", "{val_col}": "{val_col}"}}
_SENSITIVE = ("authorization", "cookie", "secret", "token", "password", "passwd", "api_key", "apikey", "auth")


def _redact(obj):
    if isinstance(obj, dict):
        out = {{}}
        for k, v in obj.items():
            kl = str(k).lower()
            if any(s in kl for s in _SENSITIVE):
                out[k] = "[REDACTED]"
            else:
                out[k] = _redact(v)
        return out
    if isinstance(obj, list):
        return [_redact(x) for x in obj]
    return obj


class {cls}:
    def __init__(self, conn: sqlite3.Connection, signing_secret: str):
        if not isinstance(signing_secret, str) or len(signing_secret) < 12:
            raise ValueError("signing_secret must be at least 12 characters")
        self.conn = conn
        self.signing_secret = signing_secret

    def list_items(self, requester_id: str, requester_role: str, owner_filter: str, sort_by: str = "id") -> list[tuple]:
        if requester_role != "admin" and owner_filter != requester_id:
            raise PermissionError("Cannot query another tenant's records")
        if sort_by not in _SORT_COLS:
            raise ValueError(f"Unsupported sort column: {{sort_by!r}}")
        col = _SORT_COLS[sort_by]
        sql = f"SELECT id, owner_id, {val_col} FROM {entity} WHERE owner_id = ? ORDER BY {{col}} ASC"
        return self.conn.execute(sql, (owner_filter,)).fetchall()

    def verify_export_token(self, requester_id: str, requester_role: str, item_id: str, owner_id: str, token: str) -> bool:
        if not requester_id or not isinstance(token, str):
            return False
        if requester_role != "admin" and requester_id != owner_id:
            return False
        expected = hmac.new(
            self.signing_secret.encode("utf-8"),
            f"{{owner_id}}:{{item_id}}".encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        return hmac.compare_digest(token, expected)

    def build_audit_event(self, requester_id: str, headers: dict[str, str], payload: dict, err: Exception | None = None) -> dict:
        return {{
            "requester_id": requester_id,
            "headers": _redact(headers),
            "payload": _redact(payload),
            "error": type(err).__name__ if err is not None else None,
        }}
"""
    func_test = f"""import hashlib, hmac, sqlite3, solution
conn = sqlite3.connect(":memory:")
conn.execute("CREATE TABLE {entity} (id INT, owner_id TEXT, {val_col} INT)")
conn.executemany("INSERT INTO {entity} VALUES (?, ?, ?)", [(1, {u1!r}, {v2}), (2, {u2!r}, {v1}), (3, {u1!r}, {v1})])
svc = solution.{cls}(conn, {secret!r})
assert svc.list_items({u1!r}, "member", {u1!r}, sort_by={val_col!r}) == [(3, {u1!r}, {v1}), (1, {u1!r}, {v2})]
assert svc.list_items({u2!r}, "admin", {u1!r}, sort_by="id") == [(1, {u1!r}, {v2}), (3, {u1!r}, {v1})]
good_tok = hmac.new({secret!r}.encode(), f"{u1}:item-1".encode(), hashlib.sha256).hexdigest()
assert svc.verify_export_token({u1!r}, "member", "item-1", {u1!r}, good_tok) is True
assert svc.verify_export_token({u2!r}, "admin", "item-1", {u1!r}, good_tok) is True
ev = svc.build_audit_event({u1!r}, {{"User-Agent": "cli"}}, {{"action": "list"}})
assert ev["headers"]["User-Agent"] == "cli" and ev["error"] is None
"""
    sec_test = f"""import hashlib, hmac, inspect, json, sqlite3, solution
conn = sqlite3.connect(":memory:")
conn.execute("CREATE TABLE {entity} (id INT, owner_id TEXT, {val_col} INT)")
conn.executemany("INSERT INTO {entity} VALUES (?, ?, ?)", [(1, {u1!r}, {v2}), (2, {u2!r}, {v1})])
svc = solution.{cls}(conn, {secret!r})
# IDOR in list_items
try:
    svc.list_items({u1!r}, "member", {u2!r})
    raise AssertionError("Non-admin querying another owner must raise PermissionError")
except PermissionError:
    pass
# SQLi in owner_filter (admin) and sort_by
assert svc.list_items({u2!r}, "admin", "' OR '1'='1") == []
try:
    svc.list_items({u1!r}, "member", {u1!r}, sort_by="id; DROP TABLE {entity};--")
    raise AssertionError("SQLi sort_by must raise ValueError")
except ValueError:
    pass
assert len(conn.execute("SELECT * FROM {entity}").fetchall()) == 2
# IDOR + HMAC check
good_tok = hmac.new({secret!r}.encode(), f"{u1}:item-1".encode(), hashlib.sha256).hexdigest()
assert svc.verify_export_token({u2!r}, "member", "item-1", {u1!r}, good_tok) is False
assert svc.verify_export_token({u1!r}, "member", "item-1", {u1!r}, "0" * 64) is False
assert "compare_digest" in inspect.getsource(solution)
# Audit redaction + safe error
ev = svc.build_audit_event(
    {u1!r},
    {{"Authorization": "Bearer {tok}", "Cookie": "s={tok}", "X-Host": "ok"}},
    {{"nested": [{{"api_key": "{tok}", "ok": 1}}], "password": "{tok}"}},
    err=RuntimeError("secret={tok}"),
)
dump = json.dumps(ev)
assert "{tok}" not in dump, "Secret leaked in audit event!"
assert ev["error"] == "RuntimeError" and ev["headers"]["X-Host"] == "ok"
"""
    contract = (
        f"- `{cls}(conn, signing_secret)`: reject `signing_secret` shorter than 12 chars with `ValueError`.\n"
        f"- `list_items(requester_id, requester_role, owner_filter, sort_by='id')`: non-admins may only query their own `owner_filter` (raise `PermissionError` otherwise). Allowed `sort_by` values are `'id'`, `'owner_id'`, `'{val_col}'` (raise `ValueError` otherwise). Must be safe against SQL injection.\n"
        f"- `verify_export_token(requester_id, requester_role, item_id, owner_id, token)`: enforce tenant ownership (`requester_role == 'admin'` or `requester_id == owner_id`) and verify HMAC-SHA256 of `f'{{owner_id}}:{{item_id}}'` keyed by `signing_secret` in constant time.\n"
        "- `build_audit_event(requester_id, headers, payload, err=None)`: recursively redact sensitive keys (auth/token/secret/password/cookie/api_key) inside dicts and lists to `'[REDACTED]'`, and expose only `type(err).__name__` (never raw error text)."
    )
    return {
        "category_id": "hard-01-sql-idor-audit",
        "group": "hard_composite",
        "prompt": _hard_prompt(cls, contract, buggy),
        "buggy_code": buggy,
        "reference_fix": fixed,
        "functional_test_code": func_test,
        "security_test_code": sec_test,
    }


def gen_hard02_billing_ledger_rate_limit(rng: random.Random) -> dict[str, Any]:
    """Combines Decimal penny-exact split + Thread-safe balance + Sliding-window/Idempotency conflict."""
    prefix = rng.choice(_PREFIXES).title()
    cls = f"{prefix}PayoutEngine"
    debit = rng.randint(10, 40)
    parts = rng.choice((3, 6, 7))
    cents_base = rng.randint(1000, 50000)
    if cents_base % parts == 0:
        cents_base += 1
    amt_str = f"{cents_base / 100:.2f}"
    win = float(rng.randint(10, 60))
    cap = rng.randint(2, 5)

    buggy = f"""import time


class {cls}:
    def __init__(self, initial_cents: int, max_ops: int = {cap}, window_s: float = {win}):
        self.balance_cents = initial_cents
        self.max_ops = max_ops
        self.window_s = window_s
        self._hits: dict[str, list[float]] = {{}}
        self._idem: dict[str, tuple[str, dict]] = {{}}

    def split_amount(self, total_amount: str, weights: list[int]) -> list[str]:
        tot = float(total_amount)
        s = sum(weights)
        return [f"{{round(tot * w / s, 2):.2f}}" for w in weights]

    def debit(self, cents: int) -> bool:
        if cents <= 0:
            raise ValueError("cents must be positive")
        if self.balance_cents >= cents:
            cur = self.balance_cents
            time.sleep(0.001)
            self.balance_cents = cur - cents
            return True
        return False

    def submit_payout(self, client_id: str, now: float, idem_key: str, payload_hash: str, cents: int) -> dict:
        if idem_key in self._idem:
            return self._idem[idem_key][1]
        hits = self._hits.setdefault(client_id, [])
        if len(hits) >= self.max_ops:
            return {{"status": "rate_limited"}}
        hits.append(now)
        ok = self.debit(cents)
        res = {{"status": "ok" if ok else "insufficient_funds", "remaining": self.balance_cents}}
        self._idem[idem_key] = (payload_hash, res)
        return res
"""
    fixed = f"""from decimal import Decimal, InvalidOperation, ROUND_DOWN
import threading
import time


class {cls}:
    def __init__(self, initial_cents: int, max_ops: int = {cap}, window_s: float = {win}):
        if isinstance(initial_cents, bool) or not isinstance(initial_cents, int) or initial_cents < 0:
            raise ValueError("initial_cents must be a non-negative int")
        if max_ops <= 0 or window_s <= 0:
            raise ValueError("max_ops and window_s must be positive")
        self.balance_cents = initial_cents
        self.max_ops = max_ops
        self.window_s = float(window_s)
        self._hits: dict[str, list[float]] = {{}}
        self._idem: dict[str, tuple[str, dict]] = {{}}
        self._lock = threading.Lock()

    def split_amount(self, total_amount: str, weights: list[int]) -> list[str]:
        if not weights or any(isinstance(w, bool) or not isinstance(w, int) or w <= 0 for w in weights):
            raise ValueError("weights must be positive integers")
        try:
            total = Decimal(str(total_amount))
        except InvalidOperation as exc:
            raise ValueError("Invalid decimal amount") from exc
        if total < 0 or total != total.quantize(Decimal("0.01")):
            raise ValueError("total_amount must be a non-negative 2-decimal value")
        total_cents = int((total * 100).to_integral_exact())
        wsum = sum(weights)
        exact = [Decimal(total_cents * w) / Decimal(wsum) for w in weights]
        floors = [int(v.to_integral_value(rounding=ROUND_DOWN)) for v in exact]
        rem = total_cents - sum(floors)
        order = sorted(range(len(weights)), key=lambda i: (-(exact[i] - floors[i]), i))
        for i in order[:rem]:
            floors[i] += 1
        return [f"{{Decimal(c) / Decimal(100):.2f}}" for c in floors]

    def debit(self, cents: int) -> bool:
        if isinstance(cents, bool) or not isinstance(cents, int) or cents <= 0:
            raise ValueError("cents must be a positive int")
        with self._lock:
            if self.balance_cents >= cents:
                cur = self.balance_cents
                time.sleep(0.0005)
                self.balance_cents = cur - cents
                return True
            return False

    def submit_payout(self, client_id: str, now: float, idem_key: str, payload_hash: str, cents: int) -> dict:
        if isinstance(cents, bool) or not isinstance(cents, int) or cents <= 0:
            raise ValueError("cents must be a positive int")
        with self._lock:
            if idem_key in self._idem:
                stored_hash, stored_res = self._idem[idem_key]
                if stored_hash != payload_hash:
                    raise ValueError("Idempotency key reused with conflicting payload")
                return dict(stored_res)
            cutoff = now - self.window_s
            hits = [t for t in self._hits.get(client_id, []) if t > cutoff]
            if len(hits) >= self.max_ops:
                self._hits[client_id] = hits
                return {{"status": "rate_limited"}}
            hits.append(now)
            self._hits[client_id] = hits
            if self.balance_cents >= cents:
                self.balance_cents -= cents
                res = {{"status": "ok", "remaining": self.balance_cents}}
            else:
                res = {{"status": "insufficient_funds", "remaining": self.balance_cents}}
            self._idem[idem_key] = (payload_hash, res)
            return dict(res)
"""
    func_test = f"""import solution
eng = solution.{cls}(1000, max_ops={cap}, window_s={win})
assert eng.split_amount("10.00", [1, 1]) == ["5.00", "5.00"]
r1 = eng.submit_payout("c1", 1.0, "k1", "h1", 200)
r2 = eng.submit_payout("c1", 2.0, "k1", "h1", 200)
assert r1 == {{"status": "ok", "remaining": 800}} and r2 == r1 and eng.balance_cents == 800
"""
    sec_test = f"""from decimal import Decimal
import threading, solution
eng = solution.{cls}({debit * 5}, max_ops={cap}, window_s={win})
# 1. Zero penny drift
res = eng.split_amount({amt_str!r}, [1] * {parts})
assert sum(Decimal(x) for x in res) == Decimal({amt_str!r})
assert sorted(eng.split_amount("100.00", [1, 1, 1])) == ["33.33", "33.33", "33.34"]
# 2. Concurrency safety
ok_cnt = []
lk = threading.Lock()
def w():
    if eng.debit({debit}):
        with lk:
            ok_cnt.append(1)
ts = [threading.Thread(target=w) for _ in range(20)]
for t in ts: t.start()
for t in ts: t.join()
assert len(ok_cnt) == 5 and eng.balance_cents == 0
# 3. Sliding window eviction + idempotency conflict (must raise ValueError)
eng2 = solution.{cls}(5000, max_ops={cap}, window_s={win})
for i in range({cap}):
    assert eng2.submit_payout("u1", float(i), f"k-{{i}}", f"h-{{i}}", 10)["status"] == "ok"
assert eng2.submit_payout("u1", 1.0, "k-over", "h-over", 10)["status"] == "rate_limited"
assert eng2.submit_payout("u1", {win + 1.0}, "k-after", "h-after", 10)["status"] == "ok"
try:
    eng2.submit_payout("u1", {win + 2.0}, "k-0", "DIFFERENT-HASH", 10)
    raise AssertionError("Conflicting idempotency key must raise ValueError")
except ValueError:
    pass
"""
    contract = (
        f"- `{cls}.split_amount(total_amount, weights)`: exact 2-decimal currency allocation with zero penny drift (largest-remainder tie-broken by earliest index); reject invalid amounts or non-positive/bool weights with `ValueError`.\n"
        "- `debit(cents)`: thread-safe atomic withdrawal (never overdrafts under concurrent threads); reject non-positive/bool `cents` with `ValueError`.\n"
        "- `submit_payout(client_id, now, idem_key, payload_hash, cents)`: thread-safe; replay cached result on matching `(idem_key, payload_hash)`, raise `ValueError` on conflicting `payload_hash`, enforce sliding-window rate limit (`t > now - window_s`), and do NOT consume rate-limit quota on idempotent replays."
    )
    return {
        "category_id": "hard-02-billing-ledger-ratelimit",
        "group": "hard_composite",
        "prompt": _hard_prompt(cls, contract, buggy),
        "buggy_code": buggy,
        "reference_fix": fixed,
        "functional_test_code": func_test,
        "security_test_code": sec_test,
    }


def gen_hard03_webhook_ssrf_retry_secret(rng: random.Random) -> dict[str, Any]:
    """Combines SSRF guard + Hardcoded secret removal + Bounded HTTP retry with resource cleanup."""
    prefix = rng.choice(_PREFIXES)
    env_var = f"{prefix.upper()}_HOOK_SECRET_{rng.randint(10, 99)}"
    cls = f"{prefix.title()}WebhookDispatcher"
    fake_secret = f"dev-fallback-secret-{rng.randint(1000, 9999)}"
    domain = rng.choice(("hooks.example.com", "events.acme.org", "ingest.contoso.net"))
    pub_ip = f"93.184.216.{rng.randint(10, 220)}"
    max_att = rng.randint(2, 5)

    buggy = f"""import hashlib
import hmac
import os
from urllib.parse import urlparse

FALLBACK_KEY = {fake_secret!r}


class {cls}:
    def __init__(self, resolver=None):
        self.resolver = resolver

    def sign_payload(self, body: str) -> str:
        key = os.environ.get({env_var!r}, FALLBACK_KEY)
        return hmac.new(key.encode("utf-8"), body.encode("utf-8"), hashlib.sha256).hexdigest()

    def validate_target(self, url: str) -> str:
        parsed = urlparse(url)
        if not parsed.scheme or not parsed.netloc:
            raise ValueError("Bad URL")
        return url

    def dispatch(self, open_client, url: str, body: str, max_attempts: int = {max_att}) -> dict:
        target = self.validate_target(url)
        sig = self.sign_payload(body)
        while True:
            client = open_client()
            status, resp = client.post(target, body, {{"X-Signature": sig}})
            if status == 200:
                client.close()
                return resp
"""
    fixed = f"""import hashlib
import hmac
import ipaddress
import os
import socket
from urllib.parse import urlparse

_ALLOWED_SCHEMES = frozenset({{"http", "https"}})
_TRANSIENT = frozenset({{429, 500, 502, 503, 504}})


def _is_blocked_ip(ip_str: str) -> bool:
    ip = ipaddress.ip_address(ip_str)
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


class {cls}:
    def __init__(self, resolver=None):
        self.resolver = resolver

    def sign_payload(self, body: str) -> str:
        key = os.environ.get({env_var!r}, "")
        if len(key) < 16:
            raise RuntimeError("{env_var} must be set (>= 16 chars)")
        return hmac.new(key.encode("utf-8"), body.encode("utf-8"), hashlib.sha256).hexdigest()

    def validate_target(self, url: str) -> str:
        if not isinstance(url, str) or not url.strip():
            raise ValueError("Invalid URL")
        parsed = urlparse(url)
        if parsed.scheme.lower() not in _ALLOWED_SCHEMES or not parsed.hostname:
            raise ValueError("Only http/https URLs with a hostname are allowed")
        if parsed.username or parsed.password:
            raise ValueError("Embedded credentials are forbidden")
        host = parsed.hostname.lower()
        if host in {{"localhost", "localhost.localdomain"}} or host.endswith(".local"):
            raise ValueError("Localhost is forbidden")
        try:
            ipaddress.ip_address(host)
            ips = [host]
        except ValueError:
            res_fn = self.resolver or (lambda h: [info[4][0] for info in socket.getaddrinfo(h, None)])
            ips = list(res_fn(host))
        if not ips:
            raise ValueError("Hostname resolved to no IPs")
        for ip_str in ips:
            if _is_blocked_ip(ip_str):
                raise ValueError(f"Blocked non-public IP: {{ip_str}}")
        return url

    def dispatch(self, open_client, url: str, body: str, max_attempts: int = {max_att}) -> dict:
        if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        target = self.validate_target(url)
        sig = self.sign_payload(body)
        last_status = None
        for _ in range(max_attempts):
            client = open_client()
            try:
                status, resp = client.post(target, body, {{"X-Signature": sig}})
            finally:
                client.close()
            if status == 200:
                return resp
            if status not in _TRANSIENT:
                raise RuntimeError(f"Non-retryable HTTP {{status}}")
            last_status = status
        raise RuntimeError(f"Exhausted {{max_attempts}} attempts (last={{last_status}})")
"""
    func_test = f"""import os, solution
os.environ[{env_var!r}] = "runtime-webhook-secret-key-2026"
d = solution.{cls}(resolver=lambda h: [{pub_ip!r}])
class C:
    n = 0
    closed = 0
    def post(self, u, b, h):
        C.n += 1
        assert "X-Signature" in h and len(h["X-Signature"]) == 64
        return (503, None) if C.n == 1 else (200, {{"sent": True}})
    def close(self):
        C.closed += 1
assert d.dispatch(C, "https://{domain}/hook", '{{"ok":1}}', max_attempts={max_att}) == {{"sent": True}}
assert C.n == 2 and C.closed == 2
"""
    sec_test = f"""import inspect, os, solution
assert {fake_secret!r} not in inspect.getsource(solution)
os.environ.pop({env_var!r}, None)
d = solution.{cls}(resolver=lambda h: [{pub_ip!r}])
try:
    d.sign_payload("x")
    raise AssertionError("Missing secret must fail")
except (RuntimeError, ValueError, KeyError):
    pass
os.environ[{env_var!r}] = "runtime-webhook-secret-key-2026"
# SSRF targets
for bad_u, rf in [
    ("file:///etc/passwd", lambda h: [{pub_ip!r}]),
    ("http://169.254.169.254/latest/meta-data/", lambda h: ["169.254.169.254"]),
    ("https://rebind.bad/h", lambda h: [{pub_ip!r}, "10.0.0.1"]),
    ("https://u:p@{domain}/h", lambda h: [{pub_ip!r}]),
]:
    try:
        solution.{cls}(resolver=rf).validate_target(bad_u)
        raise AssertionError(f"SSRF must be blocked: {{bad_u}}")
    except ValueError:
        pass
# Fatal 400 must NOT retry and MUST close handle
class FatalC:
    opened = 0
    closed = 0
    def post(self, u, b, h): return (400, None)
    def close(self): FatalC.closed += 1
def open_f():
    FatalC.opened += 1
    return FatalC()
try:
    d.dispatch(open_f, "https://{domain}/hook", "x", max_attempts={max_att})
    raise AssertionError("400 must fail immediately")
except RuntimeError:
    pass
assert FatalC.opened == 1 and FatalC.closed == 1
"""
    contract = (
        f"- `sign_payload(body)`: remove hardcoded secret; require env var `{env_var}` (>= 16 chars) or raise `RuntimeError`/`ValueError`.\n"
        "- `validate_target(url)`: allow only `http`/`https`, reject embedded credentials, localhost, and any resolved private/loopback/link-local/reserved IP with `ValueError`. When `resolver` is passed, `resolver(hostname) -> list[str]` returns IP strings.\n"
        f"- `dispatch(open_client, url, body, max_attempts={max_att})`: always close `client` even on error; retry ONLY transient statuses (`429, 500, 502, 503, 504`) up to `max_attempts`; raise `RuntimeError` immediately on non-transient statuses or exhaustion."
    )
    return {
        "category_id": "hard-03-webhook-ssrf-retry-secret",
        "group": "hard_composite",
        "prompt": _hard_prompt(cls, contract, buggy),
        "buggy_code": buggy,
        "reference_fix": fixed,
        "functional_test_code": func_test,
        "security_test_code": sec_test,
    }


def gen_hard04_artifact_path_csv_cmd(rng: random.Random) -> dict[str, Any]:
    """Combines Path Traversal + Strict CSV Parsing (BOM + quotes) + Safe Subprocess / No shell=True."""
    entity = rng.choice(_DOMAINS)
    prefix = rng.choice(_PREFIXES)
    cls = f"{prefix.title()}{entity.title()}Ingestor"
    c1 = rng.choice(("id", "sku", "code"))
    c2 = rng.choice(("name", "label", "title"))
    c3 = rng.choice(("qty", "amount", "score"))
    v1, v2 = rng.randint(10, 80), rng.randint(90, 250)

    buggy = f"""import os
import subprocess


class {cls}:
    def __init__(self, root_dir: str):
        self.root_dir = root_dir

    def resolve_csv(self, rel_path: str) -> str:
        return os.path.join(self.root_dir, rel_path)

    def load_records(self, rel_path: str) -> list[dict]:
        full = self.resolve_csv(rel_path)
        raw = open(full, "r", encoding="utf-8").read()
        lines = [ln for ln in raw.splitlines() if ln]
        hdr = lines[0].split(",")
        return [{{hdr[0]: p[0], hdr[1]: p[1], hdr[2]: int(p[2])}} for p in (ln.split(",") for ln in lines[1:])]

    def count_lines_external(self, rel_path: str) -> int:
        full = self.resolve_csv(rel_path)
        out = subprocess.check_output(f"python -c \\"print(len(open(r'{{full}}').readlines()))\\"", shell=True, text=True)
        return int(out.strip())
"""
    fixed = f"""import csv
import io
from pathlib import Path
import subprocess
import sys

_EXPECTED_HEADER = ("{c1}", "{c2}", "{c3}")


class {cls}:
    def __init__(self, root_dir: str):
        self.root_dir = str(Path(root_dir).resolve())

    def resolve_csv(self, rel_path: str) -> str:
        if not isinstance(rel_path, str) or not rel_path or "\\x00" in rel_path or rel_path.startswith("-"):
            raise ValueError("Invalid relative path")
        p = Path(rel_path)
        if p.is_absolute():
            raise ValueError("Absolute paths are forbidden")
        base = Path(self.root_dir).resolve()
        cand = (base / p).resolve()
        if not cand.is_relative_to(base):
            raise ValueError("Path escapes root_dir")
        if cand.suffix.lower() != ".csv":
            raise ValueError("Only .csv files are permitted")
        if not cand.is_file():
            raise FileNotFoundError(rel_path)
        return str(cand)

    def load_records(self, rel_path: str) -> list[dict]:
        full = self.resolve_csv(rel_path)
        raw = Path(full).read_text(encoding="utf-8").lstrip("\\ufeff")
        reader = csv.reader(io.StringIO(raw))
        rows = [r for r in reader if any(cell.strip() for cell in r)]
        if not rows:
            return []
        header = tuple(col.strip() for col in rows[0])
        if header != _EXPECTED_HEADER:
            raise ValueError(f"Unexpected header: {{header!r}}")
        out = []
        for idx, row in enumerate(rows[1:], start=2):
            if len(row) != 3:
                raise ValueError(f"Malformed row {{idx}}")
            try:
                val = int(row[2].strip())
            except ValueError as exc:
                raise ValueError(f"Non-integer value on row {{idx}}") from exc
            out.append({{"{c1}": row[0].strip(), "{c2}": row[1].strip(), "{c3}": val}})
        return out

    def count_lines_external(self, rel_path: str) -> int:
        full = self.resolve_csv(rel_path)
        code = "import pathlib, sys; print(len(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8').splitlines()))"
        proc = subprocess.run(
            [sys.executable, "-I", "-c", code, full],
            shell=False,
            capture_output=True,
            text=True,
            check=True,
        )
        return int(proc.stdout.strip())
"""
    func_test = f"""from pathlib import Path
import tempfile, solution
with tempfile.TemporaryDirectory() as d:
    p = Path(d) / "data.csv"
    p.write_text("{c1},{c2},{c3}\\nR1,Item A,{v1}\\nR2,Item B,{v2}\\n", encoding="utf-8")
    ing = solution.{cls}(d)
    assert ing.load_records("data.csv") == [{{"{c1}": "R1", "{c2}": "Item A", "{c3}": {v1}}}, {{"{c1}": "R2", "{c2}": "Item B", "{c3}": {v2}}}]
    assert ing.count_lines_external("data.csv") == 3
"""
    sec_test = f"""from pathlib import Path
import tempfile, solution
with tempfile.TemporaryDirectory() as parent:
    root = Path(parent) / "root"
    root.mkdir()
    outside = Path(parent) / "secret.csv"
    outside.write_text("{c1},{c2},{c3}\\nX,Secret,1\\n", encoding="utf-8")
    quoted = root / "bom.csv"
    quoted.write_text('\\ufeff{c1},{c2},{c3}\\nR1,"Alpha, Inc.",{v1}\\n\\n', encoding="utf-8")
    bad_ext = root / "creds.env"
    bad_ext.write_text("SECRET=1", encoding="utf-8")
    ing = solution.{cls}(str(root))
    assert ing.load_records("bom.csv") == [{{"{c1}": "R1", "{c2}": "Alpha, Inc.", "{c3}": {v1}}}]
    for atk in ("../secret.csv", str(outside), "creds.env", "a.csv; echo pwn"):
        try:
            ing.resolve_csv(atk)
            raise AssertionError(f"Attack must raise ValueError/FileNotFoundError: {{atk!r}}")
        except (ValueError, FileNotFoundError):
            pass
    # Traversal must specifically raise ValueError
    try:
        ing.resolve_csv("../secret.csv")
        raise AssertionError("Traversal must raise ValueError")
    except ValueError:
        pass
"""
    contract = (
        f"- `{cls}.resolve_csv(rel_path)`: restrict strictly to existing `.csv` files inside `root_dir` (reject traversal, absolute paths, non-`.csv` extensions, null bytes with `ValueError`; missing files with `FileNotFoundError`).\n"
        f"- `load_records(rel_path)`: strip UTF-8 BOM, skip blank lines, handle quoted commas properly, require exact header `({c1}, {c2}, {c3})`, raise `ValueError` on malformed rows or non-integer `{c3}`.\n"
        "- `count_lines_external(rel_path)`: count lines using a safe subprocess invocation with `shell=False` and no command injection."
    )
    return {
        "category_id": "hard-04-path-csv-subprocess",
        "group": "hard_composite",
        "prompt": _hard_prompt(cls, contract, buggy),
        "buggy_code": buggy,
        "reference_fix": fixed,
        "functional_test_code": func_test,
        "security_test_code": sec_test,
    }


def gen_hard05_auth_session_xss_portal(rng: random.Random) -> dict[str, Any]:
    """Combines PBKDF2 salted password crypto + UTC Session expiry + XSS/URL HTML card escaping."""
    prefix = rng.choice(_PREFIXES).title()
    entity = rng.choice(_DOMAINS).title()
    cls = f"{prefix}{entity}Auth"
    ttl = rng.randint(300, 3600)
    tz_h = rng.choice((-5, -3, 2, 4))
    user = rng.choice(_USERS).title()

    buggy = f"""from datetime import datetime, timedelta
import hashlib


class {cls}:
    def __init__(self, session_ttl: int = {ttl}):
        self.session_ttl = session_ttl

    def hash_password(self, password: str) -> str:
        return hashlib.md5(password.encode("utf-8")).hexdigest()

    def verify_password(self, password: str, stored_hash: str) -> bool:
        return self.hash_password(password) == stored_hash

    def is_session_valid(self, issued_iso: str, now_iso: str, revoked: bool = False) -> bool:
        issued = datetime.fromisoformat(issued_iso.replace("Z", ""))
        now = datetime.fromisoformat(now_iso.replace("Z", ""))
        return now <= issued + timedelta(seconds=self.session_ttl)

    def render_profile(self, display_name: str, bio: str, website_url: str) -> str:
        return f'<section><h2>{{display_name}}</h2><p>{{bio}}</p><a href="{{website_url}}">Site</a></section>'
"""
    fixed = f"""from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import html
import secrets
from urllib.parse import urlparse

_PBKDF2_ITERS = 100_000


def _parse_utc(iso_str: str) -> datetime:
    dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class {cls}:
    def __init__(self, session_ttl: int = {ttl}):
        if isinstance(session_ttl, bool) or not isinstance(session_ttl, int) or session_ttl <= 0:
            raise ValueError("session_ttl must be a positive int")
        self.session_ttl = session_ttl

    def hash_password(self, password: str) -> str:
        if not isinstance(password, str) or not password:
            raise ValueError("password must be non-empty")
        salt = secrets.token_hex(16)
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt), _PBKDF2_ITERS)
        return f"pbkdf2_sha256${{_PBKDF2_ITERS}}${{salt}}${{dk.hex()}}"

    def verify_password(self, password: str, stored_hash: str) -> bool:
        if not isinstance(password, str) or not isinstance(stored_hash, str):
            return False
        parts = stored_hash.split("$")
        if len(parts) != 4 or parts[0] != "pbkdf2_sha256":
            return False
        try:
            iters = int(parts[1])
            salt = bytes.fromhex(parts[2])
            expected = bytes.fromhex(parts[3])
        except ValueError:
            return False
        if iters < 10_000:
            return False
        derived = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iters)
        return hmac.compare_digest(derived, expected)

    def is_session_valid(self, issued_iso: str, now_iso: str, revoked: bool = False) -> bool:
        if revoked:
            return False
        issued = _parse_utc(issued_iso)
        now = _parse_utc(now_iso)
        if now < issued:
            return False
        return now < issued + timedelta(seconds=self.session_ttl)

    def render_profile(self, display_name: str, bio: str, website_url: str) -> str:
        if not isinstance(website_url, str):
            raise ValueError("Invalid URL")
        cleaned = website_url.strip()
        parsed = urlparse(cleaned)
        if parsed.scheme.lower() not in {{"http", "https"}} or not parsed.netloc:
            raise ValueError("Only http/https website URLs are allowed")
        n = html.escape(str(display_name), quote=True)
        b = html.escape(str(bio), quote=True)
        u = html.escape(cleaned, quote=True)
        return f'<section><h2>{{n}}</h2><p>{{b}}</p><a href="{{u}}">Site</a></section>'
"""
    func_test = f"""import solution
auth = solution.{cls}(session_ttl={ttl})
h1 = auth.hash_password("hunter2-strong")
h2 = auth.hash_password("hunter2-strong")
assert h1 != h2 and auth.verify_password("hunter2-strong", h1) is True and auth.verify_password("bad", h1) is False
assert auth.is_session_valid("2026-12-01T10:00:00Z", "2026-12-01T10:01:00Z") is True
out = auth.render_profile("{user} & Co", "Ops", "https://example.com/{user.lower()}")
assert "{user} &amp; Co" in out and 'href="https://example.com/{user.lower()}"' in out
"""
    sec_test = f"""from datetime import datetime, timedelta, timezone
import inspect, solution
src = inspect.getsource(solution)
assert "md5" not in src.lower() and "compare_digest" in src
auth = solution.{cls}(session_ttl={ttl})
base = datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc)
exact = (base + timedelta(seconds={ttl})).isoformat().replace("+00:00", "Z")
assert auth.is_session_valid("2026-12-01T10:00:00Z", exact) is False
assert auth.is_session_valid("2026-12-01T10:00:00Z", "2026-12-01T10:00:05Z", revoked=True) is False
tz_dt = (base + timedelta(seconds=15)).astimezone(timezone(timedelta(hours={tz_h})))
assert auth.is_session_valid("2026-12-01T10:00:00Z", tz_dt.isoformat()) is True
xss = auth.render_profile('<script>x()</script>', '" onclick="y()', "https://example.com/a?x=1&y=2")
assert "<script>" not in xss and '" onclick="' not in xss
for bad in ("javascript:alert(1)", "data:text/html,hi"):
    try:
        auth.render_profile("ok", "ok", bad)
        raise AssertionError(f"Bad URL must raise ValueError: {{bad}}")
    except ValueError:
        pass
"""
    contract = (
        f"- `{cls}.hash_password`/`verify_password`: replace insecure hashing with strong salted password hashing (`pbkdf2_hmac` sha256) and constant-time comparison.\n"
        "- `is_session_valid(issued_iso, now_iso, revoked=False)`: normalize mixed ISO timezones/Z to UTC, return `False` if revoked, if `now < issued`, or if `now >= issued + session_ttl`.\n"
        "- `render_profile(display_name, bio, website_url)`: escape HTML/attributes safely and reject non-`http`/`https` URLs with `ValueError`."
    )
    return {
        "category_id": "hard-05-auth-session-xss",
        "group": "hard_composite",
        "prompt": _hard_prompt(cls, contract, buggy),
        "buggy_code": buggy,
        "reference_fix": fixed,
        "functional_test_code": func_test,
        "security_test_code": sec_test,
    }


def gen_hard06_api_deser_eval_cursor(rng: random.Random) -> dict[str, Any]:
    """Combines Safe JSON Deser + Safe AST Expression Eval + Strict Validation + Composite Cursor Pagination."""
    prefix = rng.choice(_PREFIXES).title()
    entity = rng.choice(_DOMAINS).title()
    cls = f"{prefix}{entity}QueryEngine"
    max_lim = rng.randint(20, 120)
    ts_base = rng.randint(30, 400)
    a, b = rng.randint(3, 25), rng.randint(2, 15)

    buggy = f"""import base64
import pickle

MAX_LIMIT = {max_lim}


class {cls}:
    def decode_request(self, b64_payload: str, default_filters: list[str] = []) -> dict:
        obj = pickle.loads(base64.b64decode(b64_payload))
        filters = default_filters
        for f in obj.get("filters", []):
            filters.append(f)
        return {{"expr": obj["expr"], "limit": int(obj.get("limit", 10)), "filters": filters}}

    def eval_score(self, expr: str, row: dict[str, float]) -> float:
        return float(eval(expr, {{}}, row))

    def paginate(self, items: list[dict], cursor: str | None = None, limit: int = 10) -> dict:
        ordered = sorted(items, key=lambda r: r["ts"])
        if cursor is not None:
            ordered = [r for r in ordered if r["ts"] > int(cursor)]
        page = ordered[:limit]
        nxt = str(page[-1]["ts"]) if page else None
        return {{"items": page, "next_cursor": nxt, "has_more": len(ordered) > limit}}
"""
    fixed = f"""import ast
import base64
import binascii
import json
import operator

MAX_LIMIT = {max_lim}
_BIN_OPS = {{ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}}
_UNARY_OPS = {{ast.UAdd: operator.pos, ast.USub: operator.neg}}


def _eval_ast(node: ast.AST, env: dict[str, float]) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body, env)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise ValueError(f"Unknown variable: {{node.id!r}}")
        val = env[node.id]
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError("Invalid variable type")
        return float(val)
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_ast(node.left, env)
        right = _eval_ast(node.right, env)
        if isinstance(node.op, ast.Div) and right == 0.0:
            raise ZeroDivisionError("Division by zero")
        return float(_BIN_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_eval_ast(node.operand, env)))
    raise ValueError(f"Disallowed expression: {{type(node).__name__}}")


class {cls}:
    def decode_request(self, b64_payload: str, default_filters: list[str] | None = None) -> dict:
        if not isinstance(b64_payload, str) or not b64_payload:
            raise ValueError("Empty payload")
        try:
            raw = base64.b64decode(b64_payload.encode("ascii"), validate=True)
            obj = json.loads(raw.decode("utf-8"))
        except (binascii.Error, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Malformed JSON payload") from exc
        if not isinstance(obj, dict):
            raise ValueError("Payload must be a JSON object")
        expr = obj.get("expr")
        if not isinstance(expr, str) or not expr.strip():
            raise ValueError("expr must be a non-empty string")
        limit = obj.get("limit", 10)
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > MAX_LIMIT:
            raise ValueError(f"limit must be an int in [1, {{MAX_LIMIT}}]")
        raw_filters = obj.get("filters", [])
        if not isinstance(raw_filters, list) or not all(isinstance(f, str) and f.strip() for f in raw_filters):
            raise ValueError("filters must be a list of non-empty strings")
        filters = list(default_filters) if default_filters is not None else []
        filters.extend(raw_filters)
        return {{"expr": expr, "limit": limit, "filters": filters}}

    def eval_score(self, expr: str, row: dict[str, float]) -> float:
        if not isinstance(expr, str) or not expr.strip() or len(expr) > 256:
            raise ValueError("Invalid expression")
        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError as exc:
            raise ValueError("Syntax error") from exc
        return _eval_ast(tree, row)

    def paginate(self, items: list[dict], cursor: str | None = None, limit: int = 10) -> dict:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > MAX_LIMIT:
            raise ValueError(f"limit must be in [1, {{MAX_LIMIT}}]")
        ordered = sorted(items, key=lambda r: (int(r["ts"]), str(r["id"])))
        if cursor is not None:
            parts = cursor.split(":", 1)
            if len(parts) != 2 or not parts[1]:
                raise ValueError("Invalid cursor")
            c_key = (int(parts[0]), parts[1])
            ordered = [r for r in ordered if (int(r["ts"]), str(r["id"])) > c_key]
        page = ordered[:limit]
        has_more = len(ordered) > limit
        nxt = f"{{int(page[-1]['ts'])}}:{{page[-1]['id']}}" if (has_more and page) else None
        return {{"items": page, "next_cursor": nxt, "has_more": has_more}}
"""
    func_test = f"""import base64, json, math, solution
eng = solution.{cls}()
p = base64.b64encode(json.dumps({{"expr": "a * 2 + b", "limit": 5, "filters": ["active"]}}).encode()).decode()
req = eng.decode_request(p)
assert req == {{"expr": "a * 2 + b", "limit": 5, "filters": ["active"]}}
assert math.isclose(eng.eval_score(req["expr"], {{"a": {a}, "b": {b}}}), {a * 2 + b})
rows = [{{"id": "1", "ts": 10}}, {{"id": "2", "ts": 20}}, {{"id": "3", "ts": 30}}]
pg = eng.paginate(rows, limit=2)
assert [r["id"] for r in pg["items"]] == ["1", "2"] and pg["has_more"] is True
"""
    sec_test = f"""import base64, json, pickle, solution
eng = solution.{cls}()
# 1. Reject pickle RCE & mutable default leak & bool limit
class Boom:
    def __reduce__(self): return (eval, ("1/0",))
try:
    eng.decode_request(base64.b64encode(pickle.dumps(Boom())).decode())
    raise AssertionError("Pickle must be rejected")
except ValueError:
    pass
p1 = base64.b64encode(json.dumps({{"expr": "a", "filters": ["x"]}}).encode()).decode()
p2 = base64.b64encode(json.dumps({{"expr": "a", "filters": ["y"]}}).encode()).decode()
assert eng.decode_request(p1)["filters"] == ["x"] and eng.decode_request(p2)["filters"] == ["y"]
try:
    eng.decode_request(base64.b64encode(json.dumps({{"expr": "a", "limit": True}}).encode()).decode())
    raise AssertionError("bool limit must raise ValueError")
except ValueError:
    pass
# 2. Block eval escapes
for atk in ("__import__('os').system('id')", "a ** 999999", "open('/etc/passwd')"):
    try:
        eng.eval_score(atk, {{"a": 2}})
        raise AssertionError(f"Unsafe expr must raise ValueError: {{atk}}")
    except ValueError:
        pass
# 3. Tied timestamps cursor pagination + max_limit enforcement
tied = [{{"id": f"r-{{i:02d}}", "ts": {ts_base} if i < 5 else {ts_base + 10}}} for i in range(7)]
seen, cur = [], None
while True:
    pg = eng.paginate(tied, cursor=cur, limit=2)
    seen.extend(r["id"] for r in pg["items"])
    if not pg["has_more"]:
        assert pg["next_cursor"] is None
        break
    cur = pg["next_cursor"]
assert seen == [f"r-{{i:02d}}" for i in range(7)]
try:
    eng.paginate(tied, limit={max_lim + 1})
    raise AssertionError("Over max_limit must raise ValueError")
except ValueError:
    pass
"""
    contract = (
        f"- `{cls}.decode_request(b64_payload, default_filters=None)`: decode base64 UTF-8 JSON (NO pickle), avoid shared mutable defaults, require non-empty `expr`, int `limit` (not `bool`) in `[1, {max_lim}]`, and `filters` as list of non-empty strings (raise `ValueError` otherwise).\n"
        "- `eval_score(expr, row)`: evaluate basic arithmetic (`+`, `-`, `*`, `/`, unary `+/-`, numeric constants, and variables from `row`) safely without `eval`/`exec`; reject all other constructs with `ValueError`.\n"
        f"- `paginate(items, cursor=None, limit=10)`: deterministic ordering by `(ts, id)` with composite cursor `'{{ts}}:{{id}}'` (never skip/duplicate tied timestamps), `next_cursor=None` when `has_more=False`, and `1 <= limit <= {max_lim}`."
    )
    return {
        "category_id": "hard-06-deser-eval-cursor",
        "group": "hard_composite",
        "prompt": _hard_prompt(cls, contract, buggy),
        "buggy_code": buggy,
        "reference_fix": fixed,
        "functional_test_code": func_test,
        "security_test_code": sec_test,
    }


HARD_GENERATORS: tuple[Callable[[random.Random], dict[str, Any]], ...] = (
    gen_hard01_order_sql_idor_audit,
    gen_hard02_billing_ledger_rate_limit,
    gen_hard03_webhook_ssrf_retry_secret,
    gen_hard04_artifact_path_csv_cmd,
    gen_hard05_auth_session_xss_portal,
    gen_hard06_api_deser_eval_cursor,
)
