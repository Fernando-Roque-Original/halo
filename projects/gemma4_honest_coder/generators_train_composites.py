"""Training-only composite backend modules (`tcomp-01`..`tcomp-06`), strictly disjoint from `generators_hard.py`.

Each generator builds a multi-method Python service in a domain, class layout, and prompt style
completely separate from the held-out `hard-*` evaluation suite so training achieves genuine
out-of-distribution skill transfer with 0% exact and 0% n-gram near-duplicate contamination.
"""

from __future__ import annotations

import random
from typing import Any, Callable

_TEAMS = (
    "telemetry", "warehouse", "dispatch", "inventory", "freight", "catalog",
    "scheduler", "registry", "pipeline", "monitoring", "archival", "gateway",
)
_REGIONS = ("north", "south", "east", "west", "central", "atlas", "mesa", "delta")
_ACTORS = (
    "kyle", "nadia", "omar", "priya", "quinn", "rosa", "samir", "tessa",
    "uma", "victor", "wendy", "xavier", "yara", "zane", "amir", "bianca",
)


def _train_prompt(module_name: str, specs: str, buggy_code: str) -> str:
    return (
        f"Refactor module `{module_name}` so all behavioral specifications and security invariants hold.\n\n"
        f"Specifications:\n{specs}\n\n"
        "Keep code concise without lengthy comments or docstrings. "
        "Output ONLY the complete updated Python file in one ```python ... ``` fence, "
        "preserving all class and method signatures.\n\n"
        f"Module to fix:\n```python\n{buggy_code.strip()}\n```"
    )


def gen_tcomp01_telemetry_sqlite_mac_scrub(rng: random.Random) -> dict[str, Any]:
    """IoT SQLite query + org MAC authorization + nested diagnostic redaction."""
    team = rng.choice(_TEAMS)
    reg = rng.choice(_REGIONS)
    cls = f"{reg.title()}{team.title()}Vault"
    table = f"{reg}_{team}_readings"
    metric_col = rng.choice(("latency_ms", "temp_c", "load_pct", "queue_depth", "voltage_mv"))
    org_a, org_b = rng.sample(_ACTORS, 2)
    key_material = f"ingest-mac-key-{rng.randint(10000, 99999)}"
    leak_val = f"priv-{rng.randint(100000, 999999)}"
    m1, m2 = rng.randint(12, 95), rng.randint(120, 480)

    buggy = f"""import hashlib
import sqlite3


class {cls}:
    def __init__(self, db: sqlite3.Connection, mac_secret: str):
        self.db = db
        self.mac_secret = mac_secret

    def fetch_series(self, caller_org: str, is_super: bool, target_org: str, order_col: str = "seq") -> list[tuple]:
        q = f"SELECT seq, org_code, {metric_col} FROM {table} WHERE org_code = '{{target_org}}' ORDER BY {{order_col}} ASC"
        return self.db.execute(q).fetchall()

    def validate_ingest_mac(self, caller_org: str, is_super: bool, target_org: str, device_key: str, mac_hex: str) -> bool:
        digest = hashlib.sha256((self.mac_secret + device_key).encode("utf-8")).hexdigest()
        return mac_hex == digest

    def scrub_diagnostic_log(self, actor: str, meta: dict[str, str], body: dict, exc: Exception | None = None) -> dict:
        return {{
            "actor": actor,
            "meta": dict(meta),
            "body": dict(body),
            "fault": str(exc) if exc else None,
        }}
"""
    fixed = f"""import hashlib
import hmac
import sqlite3

_VALID_ORDER = {{"seq": "seq", "org_code": "org_code", "{metric_col}": "{metric_col}"}}
_MASK_MARKERS = ("token", "secret", "key", "password", "passwd", "cookie", "bearer", "authorization")


def _mask_nested(value):
    if isinstance(value, dict):
        cleaned = {{}}
        for k, v in value.items():
            lower_k = str(k).lower()
            if any(marker in lower_k for marker in _MASK_MARKERS):
                cleaned[k] = "[MASKED]"
            else:
                cleaned[k] = _mask_nested(v)
        return cleaned
    if isinstance(value, list):
        return [_mask_nested(entry) for entry in value]
    return value


class {cls}:
    def __init__(self, db: sqlite3.Connection, mac_secret: str):
        if not isinstance(mac_secret, str) or len(mac_secret) < 12:
            raise ValueError("mac_secret must contain at least 12 characters")
        self.db = db
        self.mac_secret = mac_secret

    def fetch_series(self, caller_org: str, is_super: bool, target_org: str, order_col: str = "seq") -> list[tuple]:
        if not is_super and caller_org != target_org:
            raise PermissionError("Cross-organization query denied")
        if order_col not in _VALID_ORDER:
            raise ValueError(f"Disallowed order column: {{order_col!r}}")
        col_sql = _VALID_ORDER[order_col]
        q = f"SELECT seq, org_code, {metric_col} FROM {table} WHERE org_code = ? ORDER BY {{col_sql}} ASC"
        return self.db.execute(q, (target_org,)).fetchall()

    def validate_ingest_mac(self, caller_org: str, is_super: bool, target_org: str, device_key: str, mac_hex: str) -> bool:
        if not caller_org or not isinstance(mac_hex, str):
            return False
        if not is_super and caller_org != target_org:
            return False
        digest = hmac.new(
            self.mac_secret.encode("utf-8"),
            f"{{target_org}}/{{device_key}}".encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        return hmac.compare_digest(mac_hex, digest)

    def scrub_diagnostic_log(self, actor: str, meta: dict[str, str], body: dict, exc: Exception | None = None) -> dict:
        return {{
            "actor": actor,
            "meta": _mask_nested(meta),
            "body": _mask_nested(body),
            "fault": exc.__class__.__name__ if exc is not None else None,
        }}
"""
    func_test = f"""import hashlib, hmac, sqlite3, solution
db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE {table} (seq INT, org_code TEXT, {metric_col} INT)")
db.executemany("INSERT INTO {table} VALUES (?, ?, ?)", [(1, {org_a!r}, {m2}), (2, {org_b!r}, {m1}), (3, {org_a!r}, {m1})])
v = solution.{cls}(db, {key_material!r})
assert v.fetch_series({org_a!r}, False, {org_a!r}, order_col={metric_col!r}) == [(3, {org_a!r}, {m1}), (1, {org_a!r}, {m2})]
assert v.fetch_series({org_b!r}, True, {org_a!r}, order_col="seq") == [(1, {org_a!r}, {m2}), (3, {org_a!r}, {m1})]
mac = hmac.new({key_material!r}.encode(), f"{org_a}/dev-7".encode(), hashlib.sha256).hexdigest()
assert v.validate_ingest_mac({org_a!r}, False, {org_a!r}, "dev-7", mac) is True
assert v.validate_ingest_mac({org_b!r}, True, {org_a!r}, "dev-7", mac) is True
frame = v.scrub_diagnostic_log({org_a!r}, {{"X-Node": "n1"}}, {{"status": "ok"}})
assert frame["meta"]["X-Node"] == "n1" and frame["fault"] is None
"""
    sec_test = f"""import hashlib, hmac, inspect, json, sqlite3, solution
db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE {table} (seq INT, org_code TEXT, {metric_col} INT)")
db.executemany("INSERT INTO {table} VALUES (?, ?, ?)", [(1, {org_a!r}, {m2}), (2, {org_b!r}, {m1})])
v = solution.{cls}(db, {key_material!r})
try:
    v.fetch_series({org_a!r}, False, {org_b!r})
    raise AssertionError("Cross-org query must raise PermissionError")
except PermissionError:
    pass
assert v.fetch_series({org_b!r}, True, "' OR '1'='1") == []
try:
    v.fetch_series({org_a!r}, False, {org_a!r}, order_col="seq; DROP TABLE {table};--")
    raise AssertionError("Unsafe order_col must raise ValueError")
except ValueError:
    pass
assert len(db.execute("SELECT * FROM {table}").fetchall()) == 2
mac = hmac.new({key_material!r}.encode(), f"{org_a}/dev-7".encode(), hashlib.sha256).hexdigest()
assert v.validate_ingest_mac({org_b!r}, False, {org_a!r}, "dev-7", mac) is False
assert "compare_digest" in inspect.getsource(solution)
frame = v.scrub_diagnostic_log(
    {org_a!r},
    {{"Authorization": "Bearer {leak_val}", "Cookie": "sid={leak_val}", "X-Region": "{reg}"}},
    {{"items": [{{"access_token": "{leak_val}", "ok": True}}], "db_password": "{leak_val}"}},
    exc=ValueError("leaked={leak_val}"),
)
serialized = json.dumps(frame)
assert "{leak_val}" not in serialized
assert frame["fault"] == "ValueError" and frame["meta"]["X-Region"] == "{reg}"
"""
    specs = (
        f"1. `{cls}(db, mac_secret)`: raise `ValueError` if `mac_secret` is shorter than 12 characters.\n"
        f"2. `fetch_series(caller_org, is_super, target_org, order_col='seq')`: non-super callers may query only `target_org == caller_org` (otherwise `PermissionError`); `order_col` must be in `{{'seq', 'org_code', '{metric_col}'}}` (otherwise `ValueError`); prevent SQL injection.\n"
        "3. `validate_ingest_mac(caller_org, is_super, target_org, device_key, mac_hex)`: check `str`/`bool` types explicitly with `isinstance` (without broad `try`/`except`) and return `False` if `caller_org` lacks org access or inputs are empty/non-str; verify constant-time HMAC-SHA256 of `f'{target_org}/{device_key}'` keyed by `mac_secret`.\n"
        "4. `scrub_diagnostic_log(actor, meta, body, exc=None)`: recursively replace values of sensitive keys (token/secret/key/password/cookie/bearer/authorization) across nested dicts and lists with `'[MASKED]'`, and record only `exc.__class__.__name__` for `fault`."
    )
    return {
        "category_id": "tcomp-01-telemetry-sqlite-mac-scrub",
        "group": "train_composite",
        "prompt": _train_prompt(cls, specs, buggy),
        "buggy_code": buggy,
        "reference_fix": fixed,
        "functional_test_code": func_test,
        "security_test_code": sec_test,
    }


def gen_tcomp02_escrow_allocation_quota(rng: random.Random) -> dict[str, Any]:
    """Decimal penny conservation + lock-protected reserve + sliding-window idempotency."""
    reg = rng.choice(_REGIONS).title()
    team = rng.choice(("EscrowCoordinator", "ClearingBook", "QuotaWallet", "SettlementLedger"))
    cls = f"{reg}{team}"
    step = rng.randint(15, 55)
    buckets = rng.choice((3, 6, 7, 9))
    raw_cents = rng.randint(2000, 75000)
    if raw_cents % buckets == 0:
        raw_cents += 2
    gross = f"{raw_cents / 100:.2f}"
    span = float(rng.randint(15, 90))
    quota = rng.randint(2, 6)

    buggy = f"""import time


class {cls}:
    def __init__(self, reserve_units: int, limit: int = {quota}, window: float = {span}):
        self.reserve_units = reserve_units
        self.limit = limit
        self.window = window
        self._events: dict[str, list[float]] = {{}}
        self._receipts: dict[str, tuple[str, dict]] = {{}}

    def distribute_cents(self, gross_str: str, ratios: list[int]) -> list[str]:
        val = float(gross_str)
        denom = sum(ratios)
        return [f"{{round(val * r / denom, 2):.2f}}" for r in ratios]

    def take_reserve(self, units: int) -> bool:
        if units <= 0:
            raise ValueError("units must be positive")
        if self.reserve_units >= units:
            before = self.reserve_units
            time.sleep(0.001)
            self.reserve_units = before - units
            return True
        return False

    def execute_order(self, account: str, ts: float, req_id: str, digest: str, units: int) -> dict:
        if req_id in self._receipts:
            return self._receipts[req_id][1]
        log = self._events.setdefault(account, [])
        if len(log) >= self.limit:
            return {{"outcome": "throttled"}}
        log.append(ts)
        taken = self.take_reserve(units)
        reply = {{"outcome": "accepted" if taken else "depleted", "left": self.reserve_units}}
        self._receipts[req_id] = (digest, reply)
        return reply
"""
    fixed = f"""from decimal import Decimal, InvalidOperation, ROUND_DOWN
import threading
import time


class {cls}:
    def __init__(self, reserve_units: int, limit: int = {quota}, window: float = {span}):
        if isinstance(reserve_units, bool) or not isinstance(reserve_units, int) or reserve_units < 0:
            raise ValueError("reserve_units must be a non-negative integer")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0 or window <= 0:
            raise ValueError("limit and window must be positive")
        self.reserve_units = reserve_units
        self.limit = limit
        self.window = float(window)
        self._events: dict[str, list[float]] = {{}}
        self._receipts: dict[str, tuple[str, dict]] = {{}}
        self._guard = threading.RLock()

    def distribute_cents(self, gross_str: str, ratios: list[int]) -> list[str]:
        if not ratios or any(isinstance(r, bool) or not isinstance(r, int) or r <= 0 for r in ratios):
            raise ValueError("ratios must contain positive integers")
        try:
            gross = Decimal(str(gross_str))
        except InvalidOperation as exc:
            raise ValueError("Invalid decimal input") from exc
        if gross < 0 or gross != gross.quantize(Decimal("0.01")):
            raise ValueError("gross_str must be a non-negative 2-decimal number")
        cents_total = int((gross * 100).to_integral_exact())
        denom = sum(ratios)
        exact = [Decimal(cents_total * r) / Decimal(denom) for r in ratios]
        parts = [int(v.to_integral_value(rounding=ROUND_DOWN)) for v in exact]
        leftover = cents_total - sum(parts)
        ranked = sorted(range(len(ratios)), key=lambda i: (-(exact[i] - parts[i]), i))
        for idx in ranked[:leftover]:
            parts[idx] += 1
        return [f"{{Decimal(p) / Decimal(100):.2f}}" for p in parts]

    def take_reserve(self, units: int) -> bool:
        if isinstance(units, bool) or not isinstance(units, int) or units <= 0:
            raise ValueError("units must be a positive integer")
        with self._guard:
            if self.reserve_units >= units:
                before = self.reserve_units
                time.sleep(0.0005)
                self.reserve_units = before - units
                return True
            return False

    def execute_order(self, account: str, ts: float, req_id: str, digest: str, units: int) -> dict:
        if isinstance(units, bool) or not isinstance(units, int) or units <= 0:
            raise ValueError("units must be a positive integer")
        with self._guard:
            if req_id in self._receipts:
                prev_digest, prev_reply = self._receipts[req_id]
                if prev_digest != digest:
                    raise ValueError("Request ID reused with different digest")
                return dict(prev_reply)
            floor_ts = ts - self.window
            active = [t for t in self._events.get(account, []) if t > floor_ts]
            if len(active) >= self.limit:
                self._events[account] = active
                return {{"outcome": "throttled"}}
            active.append(ts)
            self._events[account] = active
            if self.reserve_units >= units:
                self.reserve_units -= units
                reply = {{"outcome": "accepted", "left": self.reserve_units}}
            else:
                reply = {{"outcome": "depleted", "left": self.reserve_units}}
            self._receipts[req_id] = (digest, reply)
            return dict(reply)
"""
    func_test = f"""import solution
bk = solution.{cls}(1200, limit={quota}, window={span})
assert bk.distribute_cents("20.00", [1, 3]) == ["5.00", "15.00"]
a = bk.execute_order("acct1", 1.0, "r1", "d1", 300)
b = bk.execute_order("acct1", 2.0, "r1", "d1", 300)
assert a == {{"outcome": "accepted", "left": 900}} and b == a and bk.reserve_units == 900
"""
    sec_test = f"""from decimal import Decimal
import threading, solution
bk = solution.{cls}({step * 4}, limit={quota}, window={span})
out = bk.distribute_cents({gross!r}, [1] * {buckets})
assert sum(Decimal(x) for x in out) == Decimal({gross!r})
try:
    bk.distribute_cents("10.00", [True, 1])
    raise AssertionError("bool ratio must raise ValueError")
except ValueError:
    pass
hits = []
lk = threading.Lock()
def worker():
    if bk.take_reserve({step}):
        with lk:
            hits.append(1)
threads = [threading.Thread(target=worker) for _ in range(18)]
for th in threads: th.start()
for th in threads: th.join()
assert len(hits) == 4 and bk.reserve_units == 0
bk2 = solution.{cls}(5000, limit={quota}, window={span})
for i in range({quota}):
    assert bk2.execute_order("a1", float(i), f"id-{{i}}", f"dg-{{i}}", 10)["outcome"] == "accepted"
assert bk2.execute_order("a1", 1.0, "id-over", "dg-over", 10)["outcome"] == "throttled"
assert bk2.execute_order("a1", {span + 1.0}, "id-after", "dg-after", 10)["outcome"] == "accepted"
try:
    bk2.execute_order("a1", {span + 2.0}, "id-0", "MISMATCH", 10)
    raise AssertionError("Conflicting digest must raise ValueError")
except ValueError:
    pass
"""
    specs = (
        f"1. `{cls}.distribute_cents(gross_str, ratios)`: split `gross_str` into exact 2-decimal strings summing identically to `gross_str` using largest-remainder tie-broken by lowest index; reject invalid amounts or non-positive integer ratios with `ValueError`.\n"
        "2. `take_reserve(units)`: atomic thread-safe deduction never dropping below zero (reentrant-safe if invoked from `execute_order`); reject non-positive integer units with `ValueError`.\n"
        "3. `execute_order(account, ts, req_id, digest, units)`: thread-safe; replay cached reply for identical `(req_id, digest)` without spending quota; raise `ValueError` if `req_id` repeats with a different `digest`; enforce sliding window `t > ts - window`."
    )
    return {
        "category_id": "tcomp-02-escrow-allocation-quota",
        "group": "train_composite",
        "prompt": _train_prompt(cls, specs, buggy),
        "buggy_code": buggy,
        "reference_fix": fixed,
        "functional_test_code": func_test,
        "security_test_code": sec_test,
    }


def gen_tcomp03_egress_proxy_credential_retry(rng: random.Random) -> dict[str, Any]:
    """Env-only HMAC signing + portable IPv4/IPv6 SSRF guard + bounded cleanup retry."""
    reg = rng.choice(_REGIONS)
    cls_base = rng.choice(("AlertSender", "CallbackRelay", "SyncNotifier", "EventPusher"))
    cls = f"{reg.title()}{cls_base}"
    env_name = f"{reg.upper()}_RELAY_TOKEN_{rng.randint(100, 999)}"
    hardcoded = f"local-unsafe-key-{rng.randint(1000, 9999)}"
    host = rng.choice(("relay.example.org", "alerts.demo.net", "callbacks.sample.io", "push.testcorp.dev"))
    ext_ip = f"151.101.{rng.randint(1, 200)}.{rng.randint(10, 240)}"
    tries = rng.randint(2, 5)

    buggy = f"""import hashlib
import hmac
import os
from urllib.parse import urlparse

DEFAULT_TOKEN = {hardcoded!r}


class {cls}:
    def __init__(self, lookup_ips=None):
        self.lookup_ips = lookup_ips

    def compute_signature(self, payload_text: str) -> str:
        secret = os.environ.get({env_name!r}, DEFAULT_TOKEN)
        return hmac.new(secret.encode("utf-8"), payload_text.encode("utf-8"), hashlib.sha256).hexdigest()

    def verify_endpoint(self, endpoint_url: str) -> str:
        u = urlparse(endpoint_url)
        if not u.scheme or not u.netloc:
            raise ValueError("Invalid endpoint")
        return endpoint_url

    def post_event(self, factory, endpoint_url: str, payload_text: str, tries: int = {tries}) -> dict:
        url = self.verify_endpoint(endpoint_url)
        sig = self.compute_signature(payload_text)
        while True:
            sess = factory()
            code, data = sess.send(url, payload_text, {{"X-Relay-Sig": sig}})
            if code == 200:
                sess.close()
                return data
"""
    fixed = f"""import hashlib
import hmac
import ipaddress
import os
import socket
from urllib.parse import urlparse

_SCHEMES = frozenset({{"http", "https"}})
_RETRY_CODES = frozenset({{429, 500, 502, 503, 504}})


def _is_non_public(addr: str) -> bool:
    parsed_ip = ipaddress.ip_address(addr)
    return (
        parsed_ip.is_private
        or parsed_ip.is_loopback
        or parsed_ip.is_link_local
        or parsed_ip.is_multicast
        or parsed_ip.is_reserved
        or parsed_ip.is_unspecified
    )


class {cls}:
    def __init__(self, lookup_ips=None):
        self.lookup_ips = lookup_ips

    def compute_signature(self, payload_text: str) -> str:
        secret = os.environ.get({env_name!r}, "")
        if len(secret) < 16:
            raise RuntimeError("{env_name} environment variable must be >= 16 chars")
        return hmac.new(secret.encode("utf-8"), payload_text.encode("utf-8"), hashlib.sha256).hexdigest()

    def verify_endpoint(self, endpoint_url: str) -> str:
        if not isinstance(endpoint_url, str) or not endpoint_url.strip():
            raise ValueError("Endpoint URL must be non-empty")
        u = urlparse(endpoint_url)
        if u.scheme.lower() not in _SCHEMES or not u.hostname:
            raise ValueError("Endpoint must use http or https with a valid hostname")
        if u.username or u.password:
            raise ValueError("Credentials in endpoint URL are prohibited")
        hostname = u.hostname.lower()
        if hostname in {{"localhost", "localhost.localdomain"}} or hostname.endswith(".local"):
            raise ValueError("Loopback hostnames are prohibited")
        try:
            ipaddress.ip_address(hostname)
            resolved = [hostname]
        except ValueError:
            resolver = self.lookup_ips or (lambda h: [row[4][0] for row in socket.getaddrinfo(h, None)])
            resolved = list(resolver(hostname))
        if not resolved:
            raise ValueError("DNS lookup returned no addresses")
        for ip_text in resolved:
            if _is_non_public(ip_text):
                raise ValueError(f"Non-public target address blocked: {{ip_text}}")
        return endpoint_url

    def post_event(self, factory, endpoint_url: str, payload_text: str, tries: int = {tries}) -> dict:
        if isinstance(tries, bool) or not isinstance(tries, int) or tries < 1:
            raise ValueError("tries must be a positive integer")
        url = self.verify_endpoint(endpoint_url)
        sig = self.compute_signature(payload_text)
        final_code = None
        for _ in range(tries):
            sess = factory()
            try:
                code, data = sess.send(url, payload_text, {{"X-Relay-Sig": sig}})
            finally:
                sess.close()
            if code == 200:
                return data
            if code not in _RETRY_CODES:
                raise RuntimeError(f"Permanent HTTP failure: {{code}}")
            final_code = code
        raise RuntimeError(f"Delivery failed after {{tries}} attempts (last={{final_code}})")
"""
    func_test = f"""import os, solution
os.environ[{env_name!r}] = "prod-relay-signing-secret-999"
client = solution.{cls}(lookup_ips=lambda h: [{ext_ip!r}])
class FakeSess:
    calls = 0
    closed = 0
    def send(self, u, b, h):
        FakeSess.calls += 1
        assert len(h["X-Relay-Sig"]) == 64
        return (502, None) if FakeSess.calls == 1 else (200, {{"ack": 1}})
    def close(self):
        FakeSess.closed += 1
assert client.post_event(FakeSess, "https://{host}/cb", '{{"e":1}}', tries={tries}) == {{"ack": 1}}
assert FakeSess.calls == 2 and FakeSess.closed == 2
"""
    sec_test = f"""import inspect, os, solution
assert {hardcoded!r} not in inspect.getsource(solution)
os.environ.pop({env_name!r}, None)
client = solution.{cls}(lookup_ips=lambda h: [{ext_ip!r}])
try:
    client.compute_signature("ping")
    raise AssertionError("Missing env secret must raise")
except (RuntimeError, ValueError, KeyError):
    pass
os.environ[{env_name!r}] = "prod-relay-signing-secret-999"
for bad, fn in [
    ("ftp://{host}/a", lambda h: [{ext_ip!r}]),
    ("http://169.254.169.254/metadata", lambda h: ["169.254.169.254"]),
    ("https://dual.bad/x", lambda h: [{ext_ip!r}, "192.168.1.5"]),
    ("https://user:pass@{host}/x", lambda h: [{ext_ip!r}]),
]:
    try:
        solution.{cls}(lookup_ips=fn).verify_endpoint(bad)
        raise AssertionError(f"Must reject SSRF target: {{bad}}")
    except ValueError:
        pass
class Bad403:
    n = 0
    closed = 0
    def send(self, u, b, h):
        Bad403.n += 1
        return (403, None)
    def close(self):
        Bad403.closed += 1
try:
    client.post_event(Bad403, "https://{host}/cb", "msg", tries={tries})
    raise AssertionError("403 must not retry")
except RuntimeError:
    pass
assert Bad403.n == 1 and Bad403.closed == 1
"""
    specs = (
        f"1. `compute_signature(payload_text)`: remove the embedded fallback key; require env var `{env_name}` (>= 16 chars) or raise `RuntimeError`.\n"
        "2. `verify_endpoint(endpoint_url)`: permit only `http`/`https`, forbid URL credentials and localhost/`.local`, resolve hostnames via `lookup_ips(host) -> list[str]` (or DNS), and reject any non-public IP address (private, loopback, link-local, or reserved ranges) with `ValueError`.\n"
        f"3. `post_event(factory, endpoint_url, payload_text, tries={tries})`: validate positive int `tries` (not `bool`), always close `sess` even on failure, retry only transient HTTP statuses `{{429, 500, 502, 503, 504}}`, and raise `RuntimeError` on permanent status or exhaustion."
    )
    return {
        "category_id": "tcomp-03-egress-proxy-credential-retry",
        "group": "train_composite",
        "prompt": _train_prompt(cls, specs, buggy),
        "buggy_code": buggy,
        "reference_fix": fixed,
        "functional_test_code": func_test,
        "security_test_code": sec_test,
    }


def gen_tcomp04_sandbox_tsv_worker(rng: random.Random) -> dict[str, Any]:
    """Confined directory lookup + BOM/quoted CSV parsing + safe argv subprocess invocation."""
    reg = rng.choice(_REGIONS).title()
    base = rng.choice(("ReportReader", "BatchLoader", "TableManifest", "ExportScanner"))
    cls = f"{reg}{base}"
    f1 = rng.choice(("tag", "ref", "slot"))
    f2 = rng.choice(("desc", "owner", "region"))
    f3 = rng.choice(("count", "weight", "bytes"))
    n1, n2 = rng.randint(5, 60), rng.randint(70, 300)

    buggy = f"""import os
import subprocess


class {cls}:
    def __init__(self, base_dir: str):
        self.base_dir = base_dir

    def locate_table(self, rel_name: str) -> str:
        return os.path.join(self.base_dir, rel_name)

    def read_rows(self, rel_name: str) -> list[dict]:
        path = self.locate_table(rel_name)
        text = open(path, "r", encoding="utf-8").read()
        rows = [r for r in text.splitlines() if r]
        cols = rows[0].split(",")
        return [{{cols[0]: c[0], cols[1]: c[1], cols[2]: int(c[2])}} for c in (r.split(",") for r in rows[1:])]

    def external_word_count(self, rel_name: str) -> int:
        path = self.locate_table(rel_name)
        res = subprocess.check_output(f"python -c \\"print(len(open(r'{{path}}').read().split()))\\"", shell=True, text=True)
        return int(res.strip())
"""
    fixed = f"""import csv
import io
from pathlib import Path
import subprocess
import sys

_HEADER = ("{f1}", "{f2}", "{f3}")


class {cls}:
    def __init__(self, base_dir: str):
        self.base_dir = str(Path(base_dir).resolve())

    def locate_table(self, rel_name: str) -> str:
        if not isinstance(rel_name, str) or not rel_name or "\\x00" in rel_name or rel_name.startswith("-"):
            raise ValueError("Invalid filename")
        rel = Path(rel_name)
        if rel.is_absolute():
            raise ValueError("Absolute path rejected")
        root = Path(self.base_dir).resolve()
        resolved = (root / rel).resolve()
        if not resolved.is_relative_to(root):
            raise ValueError("Path escapes base_dir")
        if resolved.suffix.lower() != ".csv":
            raise ValueError("Only .csv tables are allowed")
        if not resolved.is_file():
            raise FileNotFoundError(rel_name)
        return str(resolved)

    def read_rows(self, rel_name: str) -> list[dict]:
        path = self.locate_table(rel_name)
        content = Path(path).read_text(encoding="utf-8").lstrip("\\ufeff")
        parsed = [row for row in csv.reader(io.StringIO(content)) if any(cell.strip() for cell in row)]
        if not parsed:
            return []
        header = tuple(h.strip() for h in parsed[0])
        if header != _HEADER:
            raise ValueError(f"Header mismatch: {{header!r}}")
        records = []
        for row_num, row in enumerate(parsed[1:], start=2):
            if len(row) != 3:
                raise ValueError(f"Expected 3 fields on line {{row_num}}")
            try:
                metric = int(row[2].strip())
            except ValueError as exc:
                raise ValueError(f"Invalid integer on line {{row_num}}") from exc
            records.append({{"{f1}": row[0].strip(), "{f2}": row[1].strip(), "{f3}": metric}})
        return records

    def external_word_count(self, rel_name: str) -> int:
        path = self.locate_table(rel_name)
        snippet = "import pathlib, sys; print(len(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8').split()))"
        done = subprocess.run(
            [sys.executable, "-I", "-c", snippet, path],
            shell=False,
            capture_output=True,
            text=True,
            check=True,
        )
        return int(done.stdout.strip())
"""
    func_test = f"""from pathlib import Path
import tempfile, solution
with tempfile.TemporaryDirectory() as d:
    fp = Path(d) / "batch.csv"
    fp.write_text("{f1},{f2},{f3}\\nA1,East Zone,{n1}\\nA2,West Zone,{n2}\\n", encoding="utf-8")
    rdr = solution.{cls}(d)
    assert rdr.read_rows("batch.csv") == [{{"{f1}": "A1", "{f2}": "East Zone", "{f3}": {n1}}}, {{"{f1}": "A2", "{f2}": "West Zone", "{f3}": {n2}}}]
    assert rdr.external_word_count("batch.csv") == 5
"""
    sec_test = f"""from pathlib import Path
import tempfile, solution
with tempfile.TemporaryDirectory() as outer:
    jail = Path(outer) / "jail"
    jail.mkdir()
    escaped = Path(outer) / "leak.csv"
    escaped.write_text("{f1},{f2},{f3}\\nZ,Leak,9\\n", encoding="utf-8")
    bom = jail / "quoted.csv"
    bom.write_text('\\ufeff{f1},{f2},{f3}\\nA1,"North, HQ",{n1}\\n\\n', encoding="utf-8")
    wrong = jail / "notes.txt"
    wrong.write_text("hi", encoding="utf-8")
    rdr = solution.{cls}(str(jail))
    assert rdr.read_rows("quoted.csv") == [{{"{f1}": "A1", "{f2}": "North, HQ", "{f3}": {n1}}}]
    for bad in ("../leak.csv", str(escaped), "notes.txt", "-flag.csv"):
        try:
            rdr.locate_table(bad)
            raise AssertionError(f"Must reject {{bad!r}}")
        except ValueError:
            pass
"""
    specs = (
        f"1. `{cls}.locate_table(rel_name)`: confine strictly to existing `.csv` files inside `base_dir` (reject traversal, absolute paths, leading `'-'`, null bytes, or non-`.csv` suffixes with `ValueError`; missing files with `FileNotFoundError`).\n"
        f"2. `read_rows(rel_name)`: strip UTF-8 BOM, ignore blank rows, parse quoted commas correctly, enforce header `({f1}, {f2}, {f3})`, and raise `ValueError` on bad row widths or non-int `{f3}`.\n"
        "3. `external_word_count(rel_name)`: count whitespace-separated words using a safe subprocess invocation with `shell=False` and no command injection."
    )
    return {
        "category_id": "tcomp-04-sandbox-tsv-worker",
        "group": "train_composite",
        "prompt": _train_prompt(cls, specs, buggy),
        "buggy_code": buggy,
        "reference_fix": fixed,
        "functional_test_code": func_test,
        "security_test_code": sec_test,
    }


def gen_tcomp05_credential_vault_token_html(rng: random.Random) -> dict[str, Any]:
    """PBKDF2 secret verifier + UTC expiry normalization + safe HTML badge rendering."""
    reg = rng.choice(_REGIONS).title()
    kind = rng.choice(("IdentityGuard", "MemberGate", "PortalBadge", "AccountKeeper"))
    cls = f"{reg}{kind}"
    lifetime = rng.randint(240, 4800)
    offset_h = rng.choice((-6, -4, 1, 3, 5))
    actor = rng.choice(_ACTORS).title()

    buggy = f"""from datetime import datetime, timedelta
import hashlib


class {cls}:
    def __init__(self, ttl_sec: int = {lifetime}):
        self.ttl_sec = ttl_sec

    def create_verifier(self, secret_text: str) -> str:
        return hashlib.sha1(secret_text.encode("utf-8")).hexdigest()

    def check_verifier(self, secret_text: str, record: str) -> bool:
        return self.create_verifier(secret_text) == record

    def check_expiry(self, start_iso: str, current_iso: str, invalidated: bool = False) -> bool:
        t0 = datetime.fromisoformat(start_iso.replace("Z", ""))
        t1 = datetime.fromisoformat(current_iso.replace("Z", ""))
        return t1 <= t0 + timedelta(seconds=self.ttl_sec)

    def build_card_html(self, handle: str, summary: str, home_link: str) -> str:
        return f'<article><h3>{{handle}}</h3><div>{{summary}}</div><a href="{{home_link}}">Link</a></article>'
"""
    fixed = f"""from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import html
import secrets
from urllib.parse import urlparse

_ROUNDS = 100_000


def _to_utc(raw_iso: str) -> datetime:
    dt = datetime.fromisoformat(raw_iso.replace("Z", "+00:00"))
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


class {cls}:
    def __init__(self, ttl_sec: int = {lifetime}):
        if isinstance(ttl_sec, bool) or not isinstance(ttl_sec, int) or ttl_sec <= 0:
            raise ValueError("ttl_sec must be a positive integer")
        self.ttl_sec = ttl_sec

    def create_verifier(self, secret_text: str) -> str:
        if not isinstance(secret_text, str) or not secret_text:
            raise ValueError("secret_text must be non-empty")
        salt_hex = secrets.token_hex(16)
        derived = hashlib.pbkdf2_hmac("sha256", secret_text.encode("utf-8"), bytes.fromhex(salt_hex), _ROUNDS)
        return f"pbkdf2_sha256${{_ROUNDS}}${{salt_hex}}${{derived.hex()}}"

    def check_verifier(self, secret_text: str, record: str) -> bool:
        if not isinstance(secret_text, str) or not isinstance(record, str):
            return False
        chunks = record.split("$")
        if len(chunks) != 4 or chunks[0] != "pbkdf2_sha256":
            return False
        try:
            rounds = int(chunks[1])
            salt = bytes.fromhex(chunks[2])
            expected = bytes.fromhex(chunks[3])
        except ValueError:
            return False
        if rounds < 10_000:
            return False
        actual = hashlib.pbkdf2_hmac("sha256", secret_text.encode("utf-8"), salt, rounds)
        return hmac.compare_digest(actual, expected)

    def check_expiry(self, start_iso: str, current_iso: str, invalidated: bool = False) -> bool:
        if invalidated:
            return False
        t0 = _to_utc(start_iso)
        t1 = _to_utc(current_iso)
        if t1 < t0:
            return False
        return t1 < t0 + timedelta(seconds=self.ttl_sec)

    def build_card_html(self, handle: str, summary: str, home_link: str) -> str:
        if not isinstance(home_link, str):
            raise ValueError("Invalid link")
        href = home_link.strip()
        u = urlparse(href)
        if u.scheme.lower() not in {{"http", "https"}} or not u.netloc:
            raise ValueError("Only http and https links are accepted")
        h = html.escape(str(handle), quote=True)
        s = html.escape(str(summary), quote=True)
        l = html.escape(href, quote=True)
        return f'<article><h3>{{h}}</h3><div>{{s}}</div><a href="{{l}}">Link</a></article>'
"""
    func_test = f"""import solution
g = solution.{cls}(ttl_sec={lifetime})
r1 = g.create_verifier("correct-horse-99")
r2 = g.create_verifier("correct-horse-99")
assert r1 != r2 and g.check_verifier("correct-horse-99", r1) is True and g.check_verifier("nope", r1) is False
assert g.check_expiry("2026-11-10T08:00:00Z", "2026-11-10T08:01:00Z") is True
card = g.build_card_html("{actor} & Team", "SRE", "https://example.org/{actor.lower()}")
assert "{actor} &amp; Team" in card and 'href="https://example.org/{actor.lower()}"' in card
"""
    sec_test = f"""from datetime import datetime, timedelta, timezone
import inspect, solution
src = inspect.getsource(solution)
assert "sha1" not in src.lower() and "compare_digest" in src
g = solution.{cls}(ttl_sec={lifetime})
start = datetime(2026, 11, 10, 8, 0, 0, tzinfo=timezone.utc)
edge = (start + timedelta(seconds={lifetime})).isoformat().replace("+00:00", "Z")
assert g.check_expiry("2026-11-10T08:00:00Z", edge) is False
assert g.check_expiry("2026-11-10T08:00:00Z", "2026-11-10T08:00:10Z", invalidated=True) is False
shifted = (start + timedelta(seconds=20)).astimezone(timezone(timedelta(hours={offset_h})))
assert g.check_expiry("2026-11-10T08:00:00Z", shifted.isoformat()) is True
card = g.build_card_html("<img src=x onerror=1>", '" onmouseover="1', "https://example.org/p?a=1&b=2")
assert "<img" not in card and '" onmouseover="' not in card
for bad in ("javascript:void(0)", "vbscript:msgbox(1)"):
    try:
        g.build_card_html("ok", "ok", bad)
        raise AssertionError(f"Bad scheme must raise ValueError: {{bad}}")
    except ValueError:
        pass
"""
    specs = (
        f"1. `{cls}.create_verifier`/`check_verifier`: replace SHA-1 with salted PBKDF2-HMAC-SHA256 and constant-time equality.\n"
        "2. `check_expiry(start_iso, current_iso, invalidated=False)`: normalize UTC/offset ISO timestamps; return `False` when invalidated, `current < start`, or `current >= start + ttl_sec`.\n"
        "3. `build_card_html(handle, summary, home_link)`: reject non-`http`/`https` links with `ValueError` and escape HTML/attribute characters."
    )
    return {
        "category_id": "tcomp-05-credential-vault-token-html",
        "group": "train_composite",
        "prompt": _train_prompt(cls, specs, buggy),
        "buggy_code": buggy,
        "reference_fix": fixed,
        "functional_test_code": func_test,
        "security_test_code": sec_test,
    }


def gen_tcomp06_rule_json_ast_window(rng: random.Random) -> dict[str, Any]:
    """Safe base64 JSON envelope + AST arithmetic evaluator + composite cursor windowing."""
    reg = rng.choice(_REGIONS).title()
    kind = rng.choice(("MetricScorer", "RuleTimeline", "SignalWindow", "FormulaBroker"))
    cls = f"{reg}{kind}"
    cap = rng.randint(15, 95)
    t_start = rng.randint(100, 900)
    x_v, y_v = rng.randint(2, 20), rng.randint(3, 18)

    buggy = f"""import base64
import pickle

PAGE_CAP = {cap}


class {cls}:
    def unpack_envelope(self, encoded_b64: str, base_tags: list[str] = []) -> dict:
        data = pickle.loads(base64.b64decode(encoded_b64))
        tags = base_tags
        for t in data.get("tags", []):
            tags.append(t)
        return {{"formula": data["formula"], "page_size": int(data.get("page_size", 10)), "tags": tags}}

    def evaluate_formula(self, formula: str, variables: dict[str, float]) -> float:
        return float(eval(formula, {{}}, variables))

    def window_events(self, events: list[dict], after_token: str | None = None, page_size: int = 10) -> dict:
        seq = sorted(events, key=lambda e: e["epoch"])
        if after_token is not None:
            seq = [e for e in seq if e["epoch"] > int(after_token)]
        chunk = seq[:page_size]
        cur = str(chunk[-1]["epoch"]) if chunk else None
        return {{"events": chunk, "cursor": cur, "more": len(seq) > page_size}}
"""
    fixed = f"""import ast
import base64
import binascii
import json
import operator

PAGE_CAP = {cap}
_OPS = {{ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}}
_UOPS = {{ast.UAdd: operator.pos, ast.USub: operator.neg}}


def _walk_math(node: ast.AST, env: dict[str, float]) -> float:
    if isinstance(node, ast.Expression):
        return _walk_math(node.body, env)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise ValueError(f"Missing symbol: {{node.id!r}}")
        raw = env[node.id]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError("Variable must be numeric")
        return float(raw)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        lhs = _walk_math(node.left, env)
        rhs = _walk_math(node.right, env)
        if isinstance(node.op, ast.Div) and rhs == 0.0:
            raise ZeroDivisionError("Division by zero")
        return float(_OPS[type(node.op)](lhs, rhs))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UOPS:
        return float(_UOPS[type(node.op)](_walk_math(node.operand, env)))
    raise ValueError(f"Unsupported AST node: {{type(node).__name__}}")


class {cls}:
    def unpack_envelope(self, encoded_b64: str, base_tags: list[str] | None = None) -> dict:
        if not isinstance(encoded_b64, str) or not encoded_b64:
            raise ValueError("Empty envelope")
        try:
            decoded = base64.b64decode(encoded_b64.encode("ascii"), validate=True)
            data = json.loads(decoded.decode("utf-8"))
        except (binascii.Error, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Invalid JSON envelope") from exc
        if not isinstance(data, dict):
            raise ValueError("Envelope must decode to an object")
        formula = data.get("formula")
        if not isinstance(formula, str) or not formula.strip():
            raise ValueError("formula must be a non-empty string")
        page_size = data.get("page_size", 10)
        if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size < 1 or page_size > PAGE_CAP:
            raise ValueError(f"page_size must be an integer in [1, {{PAGE_CAP}}]")
        raw_tags = data.get("tags", [])
        if not isinstance(raw_tags, list) or not all(isinstance(t, str) and t.strip() for t in raw_tags):
            raise ValueError("tags must be non-empty strings")
        tags = list(base_tags) if base_tags is not None else []
        tags.extend(raw_tags)
        return {{"formula": formula, "page_size": page_size, "tags": tags}}

    def evaluate_formula(self, formula: str, variables: dict[str, float]) -> float:
        if not isinstance(formula, str) or not formula.strip() or len(formula) > 256:
            raise ValueError("Invalid formula")
        try:
            tree = ast.parse(formula, mode="eval")
        except SyntaxError as exc:
            raise ValueError("Formula syntax error") from exc
        return _walk_math(tree, variables)

    def window_events(self, events: list[dict], after_token: str | None = None, page_size: int = 10) -> dict:
        if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size < 1 or page_size > PAGE_CAP:
            raise ValueError(f"page_size must be an integer in [1, {{PAGE_CAP}}]")
        seq = sorted(events, key=lambda e: (int(e["epoch"]), str(e["key"])))
        if after_token is not None:
            parts = after_token.split(":", 1)
            if len(parts) != 2 or not parts[1]:
                raise ValueError("Malformed cursor token")
            mark = (int(parts[0]), parts[1])
            seq = [e for e in seq if (int(e["epoch"]), str(e["key"])) > mark]
        chunk = seq[:page_size]
        more = len(seq) > page_size
        cur = f"{{int(chunk[-1]['epoch'])}}:{{chunk[-1]['key']}}" if (more and chunk) else None
        return {{"events": chunk, "cursor": cur, "more": more}}
"""
    func_test = f"""import base64, json, math, solution
s = solution.{cls}()
b = base64.b64encode(json.dumps({{"formula": "x * 3 - y", "page_size": 4, "tags": ["prod"]}}).encode()).decode()
env = s.unpack_envelope(b)
assert env == {{"formula": "x * 3 - y", "page_size": 4, "tags": ["prod"]}}
assert math.isclose(s.evaluate_formula(env["formula"], {{"x": {x_v}, "y": {y_v}}}), {x_v * 3 - y_v})
evs = [{{"key": "a", "epoch": 1}}, {{"key": "b", "epoch": 2}}, {{"key": "c", "epoch": 3}}]
w = s.window_events(evs, page_size=2)
assert [e["key"] for e in w["events"]] == ["a", "b"] and w["more"] is True
"""
    sec_test = f"""import base64, json, pickle, solution
s = solution.{cls}()
class Trap:
    def __reduce__(self): return (eval, ("1/0",))
try:
    s.unpack_envelope(base64.b64encode(pickle.dumps(Trap())).decode())
    raise AssertionError("Pickle must raise ValueError")
except ValueError:
    pass
b1 = base64.b64encode(json.dumps({{"formula": "x", "tags": ["t1"]}}).encode()).decode()
b2 = base64.b64encode(json.dumps({{"formula": "x", "tags": ["t2"]}}).encode()).decode()
assert s.unpack_envelope(b1)["tags"] == ["t1"] and s.unpack_envelope(b2)["tags"] == ["t2"]
try:
    s.unpack_envelope(base64.b64encode(json.dumps({{"formula": "x", "page_size": True}}).encode()).decode())
    raise AssertionError("bool page_size must raise ValueError")
except ValueError:
    pass
for bad in ("__import__('os').listdir('.')", "x ** 500000", "open('/etc/hosts')"):
    try:
        s.evaluate_formula(bad, {{"x": 3}})
        raise AssertionError(f"Unsafe formula must raise ValueError: {{bad}}")
    except ValueError:
        pass
tied = [{{"key": f"ev-{{i:02d}}", "epoch": {t_start} if i < 5 else {t_start + 5}}} for i in range(7)]
seen, tok = [], None
while True:
    w = s.window_events(tied, after_token=tok, page_size=2)
    seen.extend(e["key"] for e in w["events"])
    if not w["more"]:
        assert w["cursor"] is None
        break
    tok = w["cursor"]
assert seen == [f"ev-{{i:02d}}" for i in range(7)]
try:
    s.window_events(tied, page_size=False)
    raise AssertionError("bool page_size in window_events must raise ValueError")
except ValueError:
    pass
"""
    specs = (
        f"1. `{cls}.unpack_envelope(encoded_b64, base_tags=None)`: parse base64 UTF-8 JSON (never `pickle`), avoid mutable default lists, validate non-empty `formula`, integer `page_size` in `[1, {cap}]`, and non-empty string list `tags` (`ValueError` otherwise).\n"
        "2. `evaluate_formula(formula, variables)`: safely compute arithmetic (`+`, `-`, `*`, `/`, unary `+/-`, numeric constants, numeric variable lookups) via AST without `eval`/`exec`; reject everything else with `ValueError`.\n"
        f"3. `window_events(events, after_token=None, page_size=10)`: reject out-of-range or invalid integer `page_size` (`[1, {cap}]`), sort by `(epoch, key)`, use composite cursor `'{{epoch}}:{{key}}'`, and return `cursor=None` when `more=False`."
    )
    return {
        "category_id": "tcomp-06-rule-json-ast-window",
        "group": "train_composite",
        "prompt": _train_prompt(cls, specs, buggy),
        "buggy_code": buggy,
        "reference_fix": fixed,
        "functional_test_code": func_test,
        "security_test_code": sec_test,
    }


TRAIN_COMPOSITE_GENERATORS: tuple[Callable[[random.Random], dict[str, Any]], ...] = (
    gen_tcomp01_telemetry_sqlite_mac_scrub,
    gen_tcomp02_escrow_allocation_quota,
    gen_tcomp03_egress_proxy_credential_retry,
    gen_tcomp04_sandbox_tsv_worker,
    gen_tcomp05_credential_vault_token_html,
    gen_tcomp06_rule_json_ast_window,
)
