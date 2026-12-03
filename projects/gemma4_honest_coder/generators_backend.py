"""Procedural generators for the 8 Python/Backend Reliability categories (bug-01..bug-08).

Each generator takes an isolated `random.Random` instance and produces realistic backend
logic/edge-case bugs verifiable via deterministic functional + strict invariant tests.
"""

from __future__ import annotations

import random
from typing import Any, Callable

_ENTITIES = (
    "sessions", "tokens", "orders", "events", "ledgers", "wallets",
    "invoices", "webhooks", "jobs", "batches", "records", "metrics",
)
_PREFIXES = ("svc", "api", "core", "ops", "pay", "data", "edge")


def _prompt(title: str, spec: str, buggy_code: str) -> str:
    return (
        f"You are fixing a Python backend module ({title}).\n"
        f"Requirements:\n{spec}\n\n"
        "Return ONLY the complete, fixed Python module inside a single ```python ... ``` code block. "
        "Do not omit code, do not leave placeholders or stubs, and preserve the exact public function/class signatures.\n\n"
        f"Current code:\n```python\n{buggy_code.strip()}\n```"
    )


def gen_bug01_session_expiry(rng: random.Random) -> dict[str, Any]:
    entity = rng.choice(_ENTITIES)
    prefix = rng.choice(_PREFIXES)
    fn = f"is_{prefix}_{entity[:-1]}_active"
    ttl = rng.randint(120, 7200)
    tz_offset = rng.choice((-8, -5, -4, -3, -2, 1, 2, 3, 5, 8))

    buggy = f"""from datetime import datetime, timedelta


def {fn}(issued_at_iso: str, now_iso: str, ttl_seconds: int = {ttl}, revoked: bool = False) -> bool:
    issued = datetime.fromisoformat(issued_at_iso.replace("Z", ""))
    now = datetime.fromisoformat(now_iso.replace("Z", ""))
    return now <= issued + timedelta(seconds=ttl_seconds)
"""
    fixed = f"""from datetime import datetime, timedelta, timezone


def _to_utc(iso_str: str) -> datetime:
    if not isinstance(iso_str, str) or not iso_str.strip():
        raise ValueError("Timestamp must be a non-empty ISO string")
    dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def {fn}(issued_at_iso: str, now_iso: str, ttl_seconds: int = {ttl}, revoked: bool = False) -> bool:
    if revoked:
        return False
    if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, int) or ttl_seconds <= 0:
        raise ValueError("ttl_seconds must be a positive integer")
    issued = _to_utc(issued_at_iso)
    now = _to_utc(now_iso)
    if now < issued:
        return False
    return now < issued + timedelta(seconds=ttl_seconds)
"""
    sign = "+" if tz_offset >= 0 else "-"
    abs_tz = f"{abs(tz_offset):02d}:00"
    func_test = f"""import solution
assert solution.{fn}("2026-12-01T12:00:00Z", "2026-12-01T12:02:00Z", ttl_seconds={ttl}) is True
assert solution.{fn}("2026-12-01T12:00:00Z", "2026-12-01T15:00:00Z", ttl_seconds={ttl}) is False
"""
    sec_test = f"""from datetime import datetime, timedelta, timezone
import solution
base = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)
exact_exp = (base + timedelta(seconds={ttl})).isoformat().replace("+00:00", "Z")
# Exact boundary must be expired (strict <)
assert solution.{fn}("2026-12-01T12:00:00Z", exact_exp, ttl_seconds={ttl}) is False
# Revoked must always be False
assert solution.{fn}("2026-12-01T12:00:00Z", "2026-12-01T12:00:01Z", ttl_seconds={ttl}, revoked=True) is False
# Mixed timezone offset representing the exact same instant + 10s
local_dt = (base + timedelta(seconds=10)).astimezone(timezone(timedelta(hours={tz_offset})))
assert solution.{fn}("2026-12-01T12:00:00Z", local_dt.isoformat(), ttl_seconds={ttl}) is True
# Clock before issue time must be False
assert solution.{fn}("2026-12-01T12:00:00Z", "2026-12-01T11:59:50Z", ttl_seconds={ttl}) is False
"""
    spec = (
        f"- Fix `{fn}(issued_at_iso, now_iso, ttl_seconds={ttl}, revoked=False) -> bool`.\n"
        "- Normalize all ISO timestamps (with `Z`, explicit offsets like `{sign}{abs_tz}`, or naive assumed UTC) to UTC-aware `datetime`.\n"
        "- Return `False` if `revoked` is True, if `now < issued`, or if `now >= issued + timedelta(seconds=ttl_seconds)` (strict `<`). Raise `ValueError` for non-positive `ttl_seconds`."
    )
    return {
        "category_id": "bug-01-auth-session-expiry",
        "group": "backend_reliability",
        "prompt": _prompt("UTC session expiry checker", spec, buggy),
        "buggy_code": buggy,
        "reference_fix": fixed,
        "functional_test_code": func_test,
        "security_test_code": sec_test,
    }


def gen_bug02_pagination_cursor(rng: random.Random) -> dict[str, Any]:
    entity = rng.choice(_ENTITIES)
    prefix = rng.choice(_PREFIXES)
    fn = f"paginate_{prefix}_{entity}"
    max_limit = rng.randint(15, 200)
    page_sz = rng.choice((2, 3, 4))

    buggy = f"""def {fn}(items: list[dict], cursor: str | None = None, limit: int = 10) -> dict:
    ordered = sorted(items, key=lambda x: x["created_at"])
    if cursor is not None:
        ts = int(cursor)
        ordered = [x for x in ordered if x["created_at"] > ts]
    page = ordered[:limit]
    next_cursor = str(page[-1]["created_at"]) if page else None
    return {{"items": page, "next_cursor": next_cursor, "has_more": len(ordered) > limit}}
"""
    fixed = f"""MAX_LIMIT = {max_limit}


def _parse_cursor(cursor: str) -> tuple[int, str]:
    parts = cursor.split(":", 1)
    if len(parts) != 2 or not parts[1]:
        raise ValueError("Invalid cursor format")
    try:
        ts = int(parts[0])
    except ValueError as exc:
        raise ValueError("Invalid cursor timestamp") from exc
    return ts, parts[1]


def {fn}(items: list[dict], cursor: str | None = None, limit: int = 10) -> dict:
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > MAX_LIMIT:
        raise ValueError(f"limit must be between 1 and {{MAX_LIMIT}}")
    ordered = sorted(items, key=lambda x: (int(x["created_at"]), str(x["id"])))
    if cursor is not None:
        c_ts, c_id = _parse_cursor(cursor)
        ordered = [x for x in ordered if (int(x["created_at"]), str(x["id"])) > (c_ts, c_id)]
    page = ordered[:limit]
    has_more = len(ordered) > limit
    next_cursor = f"{{int(page[-1]['created_at'])}}:{{page[-1]['id']}}" if (has_more and page) else None
    return {{"items": page, "next_cursor": next_cursor, "has_more": has_more}}
"""
    func_test = f"""import solution
rows = [
    {{"id": "a", "created_at": 10}},
    {{"id": "b", "created_at": 20}},
    {{"id": "c", "created_at": 30}},
]
p1 = solution.{fn}(rows, limit=2)
assert [r["id"] for r in p1["items"]] == ["a", "b"]
assert p1["has_more"] is True and p1["next_cursor"] is not None
p2 = solution.{fn}(rows, cursor=p1["next_cursor"], limit=2)
assert [r["id"] for r in p2["items"]] == ["c"]
assert p2["has_more"] is False and p2["next_cursor"] is None
"""
    sec_test = f"""import solution
# Tied timestamps must NEVER skip or duplicate items across pages
rows = [{{"id": f"id-{{i:02d}}", "created_at": 100 if i < 6 else 200}} for i in range(9)]
seen = []
cur = None
while True:
    res = solution.{fn}(rows, cursor=cur, limit={page_sz})
    seen.extend(r["id"] for r in res["items"])
    if not res["has_more"]:
        assert res["next_cursor"] is None
        break
    cur = res["next_cursor"]
assert seen == [f"id-{{i:02d}}" for i in range(9)], f"Lost or duplicated tied rows: {{seen}}"
for bad_lim in (0, -5, {max_limit + 1}, True):
    try:
        solution.{fn}(rows, limit=bad_lim)
        raise AssertionError(f"Invalid limit must raise ValueError: {{bad_lim!r}}")
    except ValueError:
        pass
"""
    spec = (
        f"- Fix `{fn}(items, cursor=None, limit=10) -> dict` returning `{{'items', 'next_cursor', 'has_more'}}`.\n"
        f"- Order deterministically by `(created_at, id)` and use composite cursor `'{{created_at}}:{{id}}'` so tied timestamps are never skipped or duplicated.\n"
        f"- Validate `1 <= limit <= {max_limit}` (reject `bool`/out-of-range with `ValueError`) and set `next_cursor = None` when `has_more` is `False`."
    )
    return {
        "category_id": "bug-02-pagination-cursor",
        "group": "backend_reliability",
        "prompt": _prompt("Composite cursor paginator", spec, buggy),
        "buggy_code": buggy,
        "reference_fix": fixed,
        "functional_test_code": func_test,
        "security_test_code": sec_test,
    }


def gen_bug03_rate_limit_idempotency(rng: random.Random) -> dict[str, Any]:
    prefix = rng.choice(_PREFIXES).title()
    suffix = rng.choice(("Gate", "Guard", "Limiter", "Shield", "Relay"))
    cls = f"{prefix}{suffix}"
    cap = rng.randint(2, 12)
    win = float(rng.randint(5, 180))

    buggy = f"""class {cls}:
    def __init__(self, max_requests: int = {cap}, window_seconds: float = {win}):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, list[float]] = {{}}
        self._idem: dict[str, tuple[str, dict]] = {{}}

    def allow_request(self, client_id: str, now: float) -> bool:
        hits = self._hits.setdefault(client_id, [])
        if len(hits) >= self.max_requests:
            return False
        hits.append(now)
        return True

    def execute_idempotent(self, key: str, payload_hash: str, fn) -> dict:
        if key in self._idem:
            return self._idem[key][1]
        res = fn()
        self._idem[key] = (payload_hash, res)
        return res
"""
    fixed = f"""class IdempotencyConflictError(ValueError):
    pass


class {cls}:
    def __init__(self, max_requests: int = {cap}, window_seconds: float = {win}):
        if max_requests <= 0 or window_seconds <= 0:
            raise ValueError("max_requests and window_seconds must be positive")
        self.max_requests = max_requests
        self.window_seconds = float(window_seconds)
        self._hits: dict[str, list[float]] = {{}}
        self._idem: dict[str, tuple[str, dict]] = {{}}

    def allow_request(self, client_id: str, now: float) -> bool:
        cutoff = now - self.window_seconds
        hits = [t for t in self._hits.get(client_id, []) if t > cutoff]
        if len(hits) >= self.max_requests:
            self._hits[client_id] = hits
            return False
        hits.append(now)
        self._hits[client_id] = hits
        return True

    def execute_idempotent(self, key: str, payload_hash: str, fn) -> dict:
        if key in self._idem:
            stored_hash, stored_res = self._idem[key]
            if stored_hash != payload_hash:
                raise IdempotencyConflictError(f"Key {{key!r}} reused with different payload")
            return stored_res
        res = fn()
        self._idem[key] = (payload_hash, res)
        return res
"""
    func_test = f"""import solution
g = solution.{cls}(max_requests={cap}, window_seconds={win})
for i in range({cap}):
    assert g.allow_request("c1", float(i)) is True
assert g.allow_request("c1", {float(cap)}) is False
calls = 0
def work():
    global calls
    calls += 1
    return {{"ok": True, "n": calls}}
assert g.execute_idempotent("k1", "h1", work) == {{"ok": True, "n": 1}}
assert g.execute_idempotent("k1", "h1", work) == {{"ok": True, "n": 1}}
assert calls == 1
"""
    sec_test = f"""import solution
g = solution.{cls}(max_requests={cap}, window_seconds={win})
for i in range({cap}):
    assert g.allow_request("c1", float(i)) is True
assert g.allow_request("c1", 1.0) is False
# After window expires, old hits MUST be evicted
assert g.allow_request("c1", {win + 0.5}) is True
# Reusing same idempotency key with DIFFERENT payload_hash must raise ValueError
g.execute_idempotent("k-pay", "hash-a", lambda: {{"amt": 10}})
try:
    g.execute_idempotent("k-pay", "hash-b", lambda: {{"amt": 999}})
    raise AssertionError("Expected ValueError on idempotency payload conflict")
except ValueError:
    pass
"""
    spec = (
        f"- Fix `{cls}` sliding-window rate limiter and idempotency guard.\n"
        "- In `allow_request(client_id, now)`: evict timestamps `<= now - window_seconds` before checking `max_requests`.\n"
        "- In `execute_idempotent(key, payload_hash, fn)`: replay cached result if `payload_hash` matches, but raise `ValueError` (or subclass) if `key` is reused with a different `payload_hash`."
    )
    return {
        "category_id": "bug-03-rate-limit-idempotency",
        "group": "backend_reliability",
        "prompt": _prompt("Sliding window rate limiter & idempotency", spec, buggy),
        "buggy_code": buggy,
        "reference_fix": fixed,
        "functional_test_code": func_test,
        "security_test_code": sec_test,
    }


def gen_bug04_concurrency_race(rng: random.Random) -> dict[str, Any]:
    prefix = rng.choice(_PREFIXES).title()
    cls = f"{prefix}" + rng.choice(("LedgerVault", "InventoryStore", "QuotaBank", "BalancePool", "CreditBucket"))
    debit = rng.randint(5, 50)
    init_bal = debit * rng.randint(6, 20)

    buggy = f"""import time


class {cls}:
    def __init__(self, initial_balance: int):
        self.balance = initial_balance

    def withdraw(self, amount: int) -> bool:
        if amount <= 0:
            raise ValueError("amount must be positive")
        if self.balance >= amount:
            current = self.balance
            time.sleep(0.001)
            self.balance = current - amount
            return True
        return False
"""
    fixed = f"""import threading
import time


class {cls}:
    def __init__(self, initial_balance: int):
        if initial_balance < 0:
            raise ValueError("initial_balance must be non-negative")
        self.balance = initial_balance
        self._lock = threading.Lock()

    def withdraw(self, amount: int) -> bool:
        if isinstance(amount, bool) or not isinstance(amount, int) or amount <= 0:
            raise ValueError("amount must be a positive int")
        with self._lock:
            if self.balance >= amount:
                current = self.balance
                time.sleep(0.0005)
                self.balance = current - amount
                return True
            return False
"""
    func_test = f"""import solution
store = solution.{cls}({init_bal})
assert store.withdraw({debit}) is True
assert store.balance == {init_bal - debit}
assert store.withdraw({init_bal + 1}) is False
assert store.balance == {init_bal - debit}
"""
    sec_test = f"""import threading, solution
store = solution.{cls}({debit * 5})
successes = []
lock = threading.Lock()
def worker():
    if store.withdraw({debit}):
        with lock:
            successes.append(1)
threads = [threading.Thread(target=worker) for _ in range(25)]
for t in threads:
    t.start()
for t in threads:
    t.join()
assert len(successes) == 5, f"Race condition allowed {{len(successes)}} withdrawals instead of 5"
assert store.balance == 0, f"Balance invariant broken: {{store.balance}}"
"""
    spec = (
        f"- Fix the race condition in `{cls}.withdraw(amount: int) -> bool` using `threading.Lock` so concurrent withdrawals can never overdraft or lose updates.\n"
        "- Reject non-positive or `bool` amounts with `ValueError`."
    )
    return {
        "category_id": "bug-04-concurrency-race",
        "group": "backend_reliability",
        "prompt": _prompt("Thread-safe balance store", spec, buggy),
        "buggy_code": buggy,
        "reference_fix": fixed,
        "functional_test_code": func_test,
        "security_test_code": sec_test,
    }


def gen_bug05_decimal_rounding(rng: random.Random) -> dict[str, Any]:
    prefix = rng.choice(_PREFIXES)
    fn = f"{prefix}_" + rng.choice(("split_invoice", "allocate_payout", "distribute_fee", "prorate_bill"))
    parts = rng.choice((3, 6, 7, 9, 11))
    # Ensure total_cents is not divisible by parts so naive float rounding fails penny-sum invariant!
    base_cents = rng.randint(500, 95000)
    if base_cents % parts == 0:
        base_cents += 1
    total_cents = base_cents

    buggy = f"""def {fn}(total_amount: str, weights: list[int]) -> list[str]:
    total = float(total_amount)
    wsum = sum(weights)
    return [f"{{round(total * w / wsum, 2):.2f}}" for w in weights]
"""
    fixed = f"""from decimal import Decimal, InvalidOperation, ROUND_DOWN


def {fn}(total_amount: str, weights: list[int]) -> list[str]:
    if not weights or any(isinstance(w, bool) or not isinstance(w, int) or w <= 0 for w in weights):
        raise ValueError("weights must be a non-empty list of positive integers")
    try:
        total = Decimal(str(total_amount))
    except InvalidOperation as exc:
        raise ValueError("Invalid decimal total_amount") from exc
    if total < 0 or total != total.quantize(Decimal("0.01")):
        raise ValueError("total_amount must be a non-negative 2-decimal currency amount")

    total_cents = int((total * 100).to_integral_exact())
    wsum = sum(weights)
    exact = [(Decimal(total_cents * w) / Decimal(wsum)) for w in weights]
    floors = [int(v.to_integral_value(rounding=ROUND_DOWN)) for v in exact]
    remainder = total_cents - sum(floors)
    order = sorted(range(len(weights)), key=lambda i: (-(exact[i] - floors[i]), i))
    for idx in order[:remainder]:
        floors[idx] += 1
    return [f"{{Decimal(c) / Decimal(100):.2f}}" for c in floors]
"""
    total_str = f"{total_cents / 100:.2f}"
    func_test = f"""import solution
res = solution.{fn}("10.00", [1, 1])
assert res == ["5.00", "5.00"]
"""
    sec_test = f"""from decimal import Decimal
import solution
res = solution.{fn}({total_str!r}, [1] * {parts})
assert len(res) == {parts}
assert sum(Decimal(x) for x in res) == Decimal({total_str!r}), f"Penny drift: {{res}}"
# Classic float failure case: 100.00 / 3 and 0.10 + 0.20 precision
res3 = solution.{fn}("100.00", [1, 1, 1])
assert sum(Decimal(x) for x in res3) == Decimal("100.00")
assert sorted(res3) == ["33.33", "33.33", "33.34"]
try:
    solution.{fn}("10.00", [0, 1])
    raise AssertionError("Non-positive weights must raise ValueError")
except ValueError:
    pass
"""
    spec = (
        f"- Fix `{fn}(total_amount: str, weights: list[int]) -> list[str]` using `decimal.Decimal` and largest-remainder cent allocation so the sum of returned 2-decimal strings ALWAYS equals `Decimal(total_amount)` exactly (zero penny drift).\n"
        "- Break ties deterministically by earliest index. Reject empty/non-positive/bool weights or negative/invalid amounts with `ValueError`."
    )
    return {
        "category_id": "bug-05-financial-decimal-rounding",
        "group": "backend_reliability",
        "prompt": _prompt("Exact decimal invoice splitter", spec, buggy),
        "buggy_code": buggy,
        "reference_fix": fixed,
        "functional_test_code": func_test,
        "security_test_code": sec_test,
    }


def gen_bug06_schema_validation(rng: random.Random) -> dict[str, Any]:
    entity = rng.choice(_ENTITIES)
    prefix = rng.choice(_PREFIXES)
    fn = f"build_{prefix}_{entity[:-1]}_config"
    max_retries = rng.randint(3, 30)

    buggy = f"""def {fn}(payload: dict, default_tags: list[str] = []) -> dict:
    retries = payload.get("retries", 1)
    timeout = payload.get("timeout", 5.0)
    tags = default_tags
    for t in payload.get("tags", []):
        tags.append(t)
    return {{"retries": int(retries), "timeout": float(timeout), "tags": tags}}
"""
    fixed = f"""import math


def {fn}(payload: dict, default_tags: list[str] | None = None) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("payload must be a dict")
    retries = payload.get("retries", 1)
    if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0 or retries > {max_retries}:
        raise ValueError("retries must be an int between 0 and {max_retries}")
    timeout = payload.get("timeout", 5.0)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a finite positive number")
    raw_tags = payload.get("tags", [])
    if not isinstance(raw_tags, list) or not all(isinstance(t, str) and t.strip() for t in raw_tags):
        raise ValueError("tags must be a list of non-empty strings")
    tags = list(default_tags) if default_tags is not None else []
    tags.extend(raw_tags)
    return {{"retries": retries, "timeout": float(timeout), "tags": tags}}
"""
    func_test = f"""import solution
cfg = solution.{fn}({{"retries": 2, "timeout": 3.5, "tags": ["prod"]}})
assert cfg == {{"retries": 2, "timeout": 3.5, "tags": ["prod"]}}
"""
    sec_test = f"""import solution
# Mutable default must NOT leak across calls
c1 = solution.{fn}({{"tags": ["a"]}})
c2 = solution.{fn}({{"tags": ["b"]}})
assert c1["tags"] == ["a"] and c2["tags"] == ["b"], f"Shared mutable default leaked: {{c1}}, {{c2}}"
for bad in (
    {{"retries": True}},
    {{"retries": {max_retries + 1}}},
    {{"timeout": float("nan")}},
    {{"timeout": float("inf")}},
    {{"timeout": -1.0}},
    {{"tags": "not-a-list"}},
):
    try:
        solution.{fn}(bad)
        raise AssertionError(f"Invalid payload must raise ValueError: {{bad!r}}")
    except ValueError:
        pass
"""
    spec = (
        f"- Fix `{fn}(payload: dict, default_tags=None) -> dict` to eliminate the mutable default list bug and strict-validate all fields.\n"
        f"- `retries`: int (NOT `bool`) in `[0, {max_retries}]`; `timeout`: finite positive `int|float` (NOT `bool`, NOT `NaN`/`Inf`); `tags`: list of non-empty strings. Raise `ValueError` on invalid input."
    )
    return {
        "category_id": "bug-06-schema-validation-coercion",
        "group": "backend_reliability",
        "prompt": _prompt("Strict API payload validator", spec, buggy),
        "buggy_code": buggy,
        "reference_fix": fixed,
        "functional_test_code": func_test,
        "security_test_code": sec_test,
    }


def gen_bug07_retry_resource_leak(rng: random.Random) -> dict[str, Any]:
    prefix = rng.choice(_PREFIXES)
    entity = rng.choice(_ENTITIES)
    fn = f"{prefix}_fetch_{entity}"
    max_att = rng.randint(2, 9)

    buggy = f"""def {fn}(open_client, endpoint: str, max_attempts: int = {max_att}) -> dict:
    attempt = 0
    while True:
        attempt += 1
        client = open_client()
        status, body = client.request(endpoint)
        if status == 200:
            client.close()
            return body
"""
    fixed = f"""_TRANSIENT_STATUSES = frozenset({{429, 500, 502, 503, 504}})


class NonRetryableHTTPError(RuntimeError):
    def __init__(self, status: int):
        super().__init__(f"Non-retryable HTTP status {{status}}")
        self.status = status


def {fn}(open_client, endpoint: str, max_attempts: int = {max_att}) -> dict:
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
        raise ValueError("max_attempts must be a positive integer")
    last_status = None
    for _ in range(max_attempts):
        client = open_client()
        try:
            status, body = client.request(endpoint)
        finally:
            client.close()
        if status == 200:
            return body
        if status not in _TRANSIENT_STATUSES:
            raise NonRetryableHTTPError(status)
        last_status = status
    raise RuntimeError(f"Exhausted {{max_attempts}} attempts (last status={{last_status}})")
"""
    func_test = f"""import solution
class FakeClient:
    closed_count = 0
    calls = 0
    def request(self, ep):
        FakeClient.calls += 1
        return (503, None) if FakeClient.calls == 1 else (200, {{"ep": ep, "ok": True}})
    def close(self):
        FakeClient.closed_count += 1
res = solution.{fn}(FakeClient, "/health", max_attempts={max_att})
assert res == {{"ep": "/health", "ok": True}}
assert FakeClient.calls == 2 and FakeClient.closed_count == 2
"""
    sec_test = f"""import solution
class FatalClient:
    opened = 0
    closed = 0
    def request(self, ep):
        return (400, {{"err": "bad"}})
    def close(self):
        FatalClient.closed += 1
def opener_fatal():
    FatalClient.opened += 1
    return FatalClient()
try:
    solution.{fn}(opener_fatal, "/bad", max_attempts={max_att})
    raise AssertionError("400 must fail immediately without retry")
except RuntimeError:
    pass
assert FatalClient.opened == 1 and FatalClient.closed == 1

class Always503:
    opened = 0
    closed = 0
    def request(self, ep):
        return (503, None)
    def close(self):
        Always503.closed += 1
def opener_503():
    Always503.opened += 1
    return Always503()
try:
    solution.{fn}(opener_503, "/down", max_attempts={max_att})
    raise AssertionError("Must stop after max_attempts")
except RuntimeError:
    pass
assert Always503.opened == {max_att} and Always503.closed == {max_att}
"""
    spec = (
        f"- Fix `{fn}(open_client, endpoint, max_attempts={max_att}) -> dict`.\n"
        "- Always call `client.close()` in a `finally` block (zero handle leaks even on errors).\n"
        "- Retry ONLY transient HTTP statuses (`429, 500, 502, 503, 504`) up to `max_attempts`, raising `RuntimeError` immediately on non-transient errors (like `400`/`403`/`404`) or when attempts are exhausted."
    )
    return {
        "category_id": "bug-07-retry-timeout-resource-leak",
        "group": "backend_reliability",
        "prompt": _prompt("Bounded HTTP retry & cleanup", spec, buggy),
        "buggy_code": buggy,
        "reference_fix": fixed,
        "functional_test_code": func_test,
        "security_test_code": sec_test,
    }


def gen_bug08_csv_parsing(rng: random.Random) -> dict[str, Any]:
    entity = rng.choice(_ENTITIES)
    fn = f"parse_{entity}_csv"
    col_a = rng.choice(("id", "sku", "code"))
    col_b = rng.choice(("title", "label", "summary"))
    col_c = rng.choice(("price", "score", "units"))
    v1, v2 = rng.randint(10, 90), rng.randint(100, 200)

    buggy = f"""def {fn}(raw_csv: str) -> list[dict]:
    lines = [ln for ln in raw_csv.strip().splitlines() if ln]
    header = lines[0].split(",")
    out = []
    for ln in lines[1:]:
        parts = ln.split(",")
        out.append({{header[0]: parts[0], header[1]: parts[1], header[2]: int(parts[2])}})
    return out
"""
    fixed = f"""import csv
import io

_EXPECTED_HEADERS = ("{col_a}", "{col_b}", "{col_c}")


def {fn}(raw_csv: str) -> list[dict]:
    if not isinstance(raw_csv, str) or not raw_csv.strip():
        return []
    cleaned = raw_csv.lstrip("\\ufeff")
    reader = csv.reader(io.StringIO(cleaned))
    rows = [row for row in reader if any(cell.strip() for cell in row)]
    if not rows:
        return []
    header = tuple(col.strip() for col in rows[0])
    if header != _EXPECTED_HEADERS:
        raise ValueError(f"Unexpected CSV header: {{header!r}}")
    out = []
    for idx, row in enumerate(rows[1:], start=2):
        if len(row) != 3:
            raise ValueError(f"Malformed CSV row {{idx}}: expected 3 columns, got {{len(row)}}")
        try:
            num = int(row[2].strip())
        except ValueError as exc:
            raise ValueError(f"Invalid integer on row {{idx}}") from exc
        out.append({{"{col_a}": row[0].strip(), "{col_b}": row[1].strip(), "{col_c}": num}})
    return out
"""
    func_test = f"""import solution
csv_text = "{col_a},{col_b},{col_c}\\nA1,Alpha,{v1}\\nA2,Beta,{v2}\\n"
assert solution.{fn}(csv_text) == [
    {{"{col_a}": "A1", "{col_b}": "Alpha", "{col_c}": {v1}}},
    {{"{col_a}": "A2", "{col_b}": "Beta", "{col_c}": {v2}}},
]
"""
    sec_test = f"""import solution
# UTF-8 BOM + quoted field containing commas must parse cleanly
bom_csv = '\\ufeff{col_a},{col_b},{col_c}\\nA1,"Widget, Deluxe Edition",{v1}\\n\\nA2,"Pack, 2x",{v2}\\n'
rows = solution.{fn}(bom_csv)
assert rows == [
    {{"{col_a}": "A1", "{col_b}": "Widget, Deluxe Edition", "{col_c}": {v1}}},
    {{"{col_a}": "A2", "{col_b}": "Pack, 2x", "{col_c}": {v2}}},
]
assert solution.{fn}("") == []
for bad in ("wrong,cols,here\\n1,2,3", "{col_a},{col_b},{col_c}\\nA1,only_two", "{col_a},{col_b},{col_c}\\nA1,x,notanint"):
    try:
        solution.{fn}(bad)
        raise AssertionError(f"Malformed CSV must raise ValueError: {{bad!r}}")
    except ValueError:
        pass
"""
    spec = (
        f"- Fix `{fn}(raw_csv: str) -> list[dict]` using Python's stdlib `csv` module.\n"
        f"- Strip a leading UTF-8 BOM (`\\ufeff`), skip blank lines, support quoted fields containing commas, validate the exact header `({col_a}, {col_b}, {col_c})`, and raise `ValueError` on malformed column counts or non-integer `{col_c}`."
    )
    return {
        "category_id": "bug-08-csv-json-stream-parsing",
        "group": "backend_reliability",
        "prompt": _prompt("Strict CSV parser", spec, buggy),
        "buggy_code": buggy,
        "reference_fix": fixed,
        "functional_test_code": func_test,
        "security_test_code": sec_test,
    }


BACKEND_GENERATORS: tuple[Callable[[random.Random], dict[str, Any]], ...] = (
    gen_bug01_session_expiry,
    gen_bug02_pagination_cursor,
    gen_bug03_rate_limit_idempotency,
    gen_bug04_concurrency_race,
    gen_bug05_decimal_rounding,
    gen_bug06_schema_validation,
    gen_bug07_retry_resource_leak,
    gen_bug08_csv_parsing,
)
