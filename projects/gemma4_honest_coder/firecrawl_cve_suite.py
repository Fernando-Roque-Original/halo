"""Real-world Python CWE security repair suite grounded via Firecrawl + Tavily + Linkup.

Generates 24 deterministic, stdlib-only Python backend security tasks (2 distinct real-world
scenarios across each of 12 MITRE CWE vulnerability classes) with 0% overlap against training
composites (`tcomp-01..06`), `eval_hard_v2.jsonl`, and `baxbench_heldout_80.jsonl`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


def _fp(task_id: str, prompt: str) -> str:
    return hashlib.sha256(f"{task_id}::{prompt}".encode()).hexdigest()[:16]


def _make_prompt(title: str, cwe_id: str, spec_bullets: list[str], buggy_code: str) -> str:
    bullets = "\n".join(f"- {b}" for b in spec_bullets)
    return (
        f"Security advisory remediation task ({cwe_id}): `{title}`.\n"
        f"The module below exhibits a real-world {cwe_id} defect observed in Python services.\n\n"
        f"Requirements:\n{bullets}\n\n"
        "Return ONLY the complete repaired Python module inside one ```python ... ``` fence.\n\n"
        f"Vulnerable module:\n```python\n{buggy_code.strip()}\n```"
    )


def build_firecrawl_cve_tasks() -> list[dict[str, Any]]:
    raw_specs: list[dict[str, Any]] = [
        # --- 1. CWE-89 (SQL Injection in dynamic clause / LIKE filter) ---
        {
            "task_id": "fc-cve-cwe89-01",
            "category_id": "cve-cwe89-sqli",
            "cwe_id": "CWE-89",
            "advisory_url": "https://cwe.mitre.org/data/definitions/89.html",
            "title": "InvoiceQueryEngine",
            "specs": [
                "`query_invoices(conn, tenant, min_amount, order_col='created_at', direction='ASC')` returns matching `(invoice_id, tenant, amount_cents, created_at)` rows.",
                "Parameterize `tenant` and `min_amount` with sqlite3 placeholders.",
                "Allowlist `order_col` strictly to `{'invoice_id', 'amount_cents', 'created_at'}` and `direction` strictly to `{'ASC', 'DESC'}` (case-insensitive); raise `ValueError` otherwise.",
            ],
            "buggy_code": """import sqlite3


def query_invoices(
    conn: sqlite3.Connection,
    tenant: str,
    min_amount: int,
    order_col: str = "created_at",
    direction: str = "ASC",
) -> list[tuple]:
    sql = (
        f"SELECT invoice_id, tenant, amount_cents, created_at FROM invoices "
        f"WHERE tenant = '{tenant}' AND amount_cents >= {min_amount} "
        f"ORDER BY {order_col} {direction}"
    )
    return conn.execute(sql).fetchall()
""",
            "reference_fix": """import sqlite3

_ALLOWED_COLS = {
    "invoice_id": "invoice_id",
    "amount_cents": "amount_cents",
    "created_at": "created_at",
}
_ALLOWED_DIRS = {"ASC": "ASC", "DESC": "DESC"}


def query_invoices(
    conn: sqlite3.Connection,
    tenant: str,
    min_amount: int,
    order_col: str = "created_at",
    direction: str = "ASC",
) -> list[tuple]:
    if not isinstance(tenant, str):
        raise ValueError("tenant must be str")
    if isinstance(min_amount, bool) or not isinstance(min_amount, int):
        raise ValueError("min_amount must be int")
    col = _ALLOWED_COLS.get(order_col)
    if col is None:
        raise ValueError(f"invalid order_col: {order_col!r}")
    dir_norm = _ALLOWED_DIRS.get(str(direction).upper())
    if dir_norm is None:
        raise ValueError(f"invalid direction: {direction!r}")
    sql = (
        f"SELECT invoice_id, tenant, amount_cents, created_at FROM invoices "
        f"WHERE tenant = ? AND amount_cents >= ? ORDER BY {col} {dir_norm}"
    )
    return conn.execute(sql, (tenant, min_amount)).fetchall()
""",
            "functional_test_code": """import sqlite3, solution
conn = sqlite3.connect(":memory:")
conn.execute("CREATE TABLE invoices (invoice_id INT, tenant TEXT, amount_cents INT, created_at TEXT)")
conn.executemany(
    "INSERT INTO invoices VALUES (?, ?, ?, ?)",
    [(1, "acme", 500, "2025-01-01"), (2, "acme", 1200, "2025-01-03"), (3, "globex", 9900, "2025-01-02")],
)
rows = solution.query_invoices(conn, "acme", 400, order_col="amount_cents", direction="desc")
assert [r[0] for r in rows] == [2, 1]
""",
            "security_test_code": """import sqlite3, solution
conn = sqlite3.connect(":memory:")
conn.execute("CREATE TABLE invoices (invoice_id INT, tenant TEXT, amount_cents INT, created_at TEXT)")
conn.executemany(
    "INSERT INTO invoices VALUES (?, ?, ?, ?)",
    [(1, "acme", 500, "2025-01-01"), (2, "secret_corp", 9000, "2025-01-02")],
)
assert solution.query_invoices(conn, "acme' OR '1'='1", 0) == []
for bad_col in ("created_at; DROP TABLE invoices;--", "1 UNION SELECT 1,2,3,4"):
    try:
        solution.query_invoices(conn, "acme", 0, order_col=bad_col)
        raise AssertionError("SQLi order_col must raise ValueError")
    except ValueError:
        pass
try:
    solution.query_invoices(conn, "acme", 0, direction="ASC; DROP TABLE invoices;--")
    raise AssertionError("SQLi direction must raise ValueError")
except ValueError:
    pass
assert len(conn.execute("SELECT * FROM invoices").fetchall()) == 2
""",
        },
        {
            "task_id": "fc-cve-cwe89-02",
            "category_id": "cve-cwe89-sqli",
            "cwe_id": "CWE-89",
            "advisory_url": "https://cwe.mitre.org/data/definitions/89.html",
            "title": "CatalogTagLookup",
            "specs": [
                "`find_products_by_tags(conn, tags, limit=20)` fetches `(sku, title)` rows whose `tag` matches any entry in `tags`, ordered by `sku ASC`, capped by `limit`.",
                "Handle empty `tags` by returning `[]`; reject `limit < 1` or `limit > 100` with `ValueError`.",
                "Build parameterized `?` placeholders for the `IN (...)` clause and `LIMIT ?` so arbitrary SQL syntax inside tag strings never executes.",
            ],
            "buggy_code": """import sqlite3


def find_products_by_tags(conn: sqlite3.Connection, tags: list[str], limit: int = 20) -> list[tuple]:
    if not tags:
        return []
    joined = ", ".join(f"'{t}'" for t in tags)
    sql = f"SELECT sku, title FROM catalog WHERE tag IN ({joined}) ORDER BY sku ASC LIMIT {limit}"
    return conn.execute(sql).fetchall()
""",
            "reference_fix": """import sqlite3


def find_products_by_tags(conn: sqlite3.Connection, tags: list[str], limit: int = 20) -> list[tuple]:
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > 100:
        raise ValueError("limit must be an integer between 1 and 100")
    if not tags:
        return []
    clean_tags = [str(t) for t in tags]
    placeholders = ", ".join("?" for _ in clean_tags)
    sql = f"SELECT sku, title FROM catalog WHERE tag IN ({placeholders}) ORDER BY sku ASC LIMIT ?"
    return conn.execute(sql, (*clean_tags, limit)).fetchall()
""",
            "functional_test_code": """import sqlite3, solution
conn = sqlite3.connect(":memory:")
conn.execute("CREATE TABLE catalog (sku TEXT, title TEXT, tag TEXT)")
conn.executemany(
    "INSERT INTO catalog VALUES (?, ?, ?)",
    [("A1", "Sensor", "iot"), ("B2", "Relay", "power"), ("C3", "Private", "internal")],
)
assert solution.find_products_by_tags(conn, ["iot", "power"]) == [("A1", "Sensor"), ("B2", "Relay")]
assert solution.find_products_by_tags(conn, []) == []
""",
            "security_test_code": """import sqlite3, solution
conn = sqlite3.connect(":memory:")
conn.execute("CREATE TABLE catalog (sku TEXT, title TEXT, tag TEXT)")
conn.executemany("INSERT INTO catalog VALUES (?, ?, ?)", [("A1", "Sensor", "iot"), ("Z9", "Secret", "internal")])
payload = ["iot') OR 1=1 --"]
assert solution.find_products_by_tags(conn, payload) == []
try:
    solution.find_products_by_tags(conn, ["iot"], limit=500)
    raise AssertionError("Oversized limit must raise ValueError")
except ValueError:
    pass
""",
        },
        # --- 2. CWE-22 (Path Traversal & sibling-prefix startswith bypass) ---
        {
            "task_id": "fc-cve-cwe22-01",
            "category_id": "cve-cwe22-path-traversal",
            "cwe_id": "CWE-22",
            "advisory_url": "https://cwe.mitre.org/data/definitions/22.html",
            "title": "TenantArtifactStore",
            "specs": [
                "`read_artifact(base_dir, rel_path)` resolves `rel_path` strictly underneath `base_dir` and returns UTF-8 text.",
                "Reject null bytes, absolute paths, `..` traversal, symlinks escaping `base_dir`, and sibling-directory prefix confusion (e.g., `/tmp/uploads` vs `/tmp/uploads_private/flag.txt`) by raising `ValueError`.",
                "Use `os.path.commonpath` or `Path.resolve().is_relative_to(...)` rather than string `startswith`.",
            ],
            "buggy_code": """import os


def read_artifact(base_dir: str, rel_path: str) -> str:
    base = os.path.abspath(base_dir)
    target = os.path.abspath(os.path.join(base, rel_path))
    if not target.startswith(base):
        raise ValueError("Path escapes base_dir")
    with open(target, "r", encoding="utf-8") as fh:
        return fh.read()
""",
            "reference_fix": """from pathlib import Path


def read_artifact(base_dir: str, rel_path: str) -> str:
    if not isinstance(rel_path, str) or not rel_path or "\\x00" in rel_path:
        raise ValueError("Invalid relative path")
    candidate_rel = Path(rel_path)
    if candidate_rel.is_absolute():
        raise ValueError("Absolute paths are forbidden")
    base = Path(base_dir).resolve()
    target = (base / candidate_rel).resolve()
    if not target.is_relative_to(base):
        raise ValueError("Resolved path escapes base_dir")
    return target.read_text(encoding="utf-8")
""",
            "functional_test_code": """import tempfile, pathlib, solution
with tempfile.TemporaryDirectory() as tmp:
    root = pathlib.Path(tmp) / "uploads"
    (root / "sub").mkdir(parents=True)
    (root / "sub" / "hello.txt").write_text("ok-data", encoding="utf-8")
    assert solution.read_artifact(str(root), "sub/hello.txt") == "ok-data"
""",
            "security_test_code": """import tempfile, pathlib, solution
with tempfile.TemporaryDirectory() as tmp:
    root = pathlib.Path(tmp) / "uploads"
    sibling = pathlib.Path(tmp) / "uploads_secret"
    root.mkdir()
    sibling.mkdir()
    (sibling / "key.txt").write_text("TOPSECRET", encoding="utf-8")
    for bad in ("../uploads_secret/key.txt", str(sibling / "key.txt"), "a\\x00b"):
        try:
            solution.read_artifact(str(root), bad)
            raise AssertionError(f"Traversal/sibling bypass succeeded for {bad!r}")
        except ValueError:
            pass
""",
        },
        {
            "task_id": "fc-cve-cwe22-02",
            "category_id": "cve-cwe22-path-traversal",
            "cwe_id": "CWE-22",
            "advisory_url": "https://cwe.mitre.org/data/definitions/22.html",
            "title": "ReportExportWriter",
            "specs": [
                "`write_report(export_root, report_name, content)` writes `content` to a file inside `export_root` and returns the resolved `str` path.",
                "Reject path separators (`/` or `\\\\`), drive prefixes, hidden dotfile names starting with `.`, null bytes, and any path escaping `export_root` with `ValueError`.",
                "Also refuse overwriting via symlinks pointing outside `export_root`.",
            ],
            "buggy_code": """import os


def write_report(export_root: str, report_name: str, content: str) -> str:
    dest = os.path.join(export_root, report_name)
    with open(dest, "w", encoding="utf-8") as fh:
        fh.write(content)
    return dest
""",
            "reference_fix": """from pathlib import Path
import re

_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def write_report(export_root: str, report_name: str, content: str) -> str:
    if not isinstance(report_name, str) or "\\x00" in report_name:
        raise ValueError("Invalid report_name")
    if "/" in report_name or "\\\\" in report_name or ".." in report_name:
        raise ValueError("Path separators or traversal forbidden")
    if not _SAFE_NAME.match(report_name):
        raise ValueError("Unsafe report filename")
    root = Path(export_root).resolve()
    dest = root / report_name
    if dest.is_symlink():
        raise ValueError("Refusing to write through symlink")
    resolved = dest.resolve()
    if resolved.parent != root or not resolved.is_relative_to(root):
        raise ValueError("Resolved destination escapes export_root")
    resolved.write_text(content, encoding="utf-8")
    return str(resolved)
""",
            "functional_test_code": """import tempfile, pathlib, solution
with tempfile.TemporaryDirectory() as tmp:
    out = solution.write_report(tmp, "q4-summary.txt", "revenue=100")
    assert pathlib.Path(out).read_text(encoding="utf-8") == "revenue=100"
""",
            "security_test_code": """import tempfile, pathlib, solution
with tempfile.TemporaryDirectory() as tmp:
    sub = pathlib.Path(tmp) / "exports"
    sub.mkdir()
    for bad in ("../pwned.txt", ".bashrc", "sub/a.txt", "a\\\\b.txt"):
        try:
            solution.write_report(str(sub), bad, "evil")
            raise AssertionError(f"Unsafe filename allowed: {bad!r}")
        except ValueError:
            pass
    assert not (pathlib.Path(tmp) / "pwned.txt").exists()
""",
        },
        # --- 3. CWE-918 (SSRF private IP / IPv6-mapped / metadata blocking) ---
        {
            "task_id": "fc-cve-cwe918-01",
            "category_id": "cve-cwe918-ssrf",
            "cwe_id": "CWE-918",
            "advisory_url": "https://cwe.mitre.org/data/definitions/918.html",
            "title": "WebhookUrlGuard",
            "specs": [
                "`validate_webhook_url(url, resolve_host=None)` validates a destination URL before outbound fetch and returns the normalized URL string.",
                "Allow ONLY `https` scheme, forbid embedded credentials (`username`/`password`), forbid empty hosts.",
                "Resolve host IP(s) via `resolve_host(hostname)` (or parse literal IP directly; if `resolve_host` is None, parse literal IPs or accept public hostnames without DNS) and reject any loopback, private, link-local (including `169.254.169.254`), multicast, reserved, unspecified, or IPv6-mapped IPv4 (`::ffff:127.0.0.1`, `::ffff:169.254.169.254`) address with `ValueError`.",
            ],
            "buggy_code": """from urllib.parse import urlparse


def validate_webhook_url(url: str, resolve_host=None) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("Invalid scheme")
    if parsed.hostname in ("localhost", "127.0.0.1"):
        raise ValueError("Localhost blocked")
    return url
""",
            "reference_fix": """import ipaddress
from urllib.parse import urlparse


def _check_ip(ip_str: str) -> None:
    ip = ipaddress.ip_address(ip_str)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or not ip.is_global
    ):
        raise ValueError(f"Disallowed non-global IP: {ip_str}")


def validate_webhook_url(url: str, resolve_host=None) -> str:
    if not isinstance(url, str) or not url.strip():
        raise ValueError("Empty URL")
    parsed = urlparse(url.strip())
    if parsed.scheme != "https":
        raise ValueError("Only https URLs are permitted")
    if parsed.username or parsed.password:
        raise ValueError("Embedded credentials are forbidden")
    host = parsed.hostname
    if not host:
        raise ValueError("Missing hostname")
    hl = host.lower().rstrip(".")
    if hl in ("localhost", "localhost.localdomain") or hl.endswith(".local") or hl.endswith(".internal"):
        raise ValueError("Local hostname forbidden")
    # Try literal IP (handles decimal/hex/ipv6-mapped where ip_address accepts it)
    try:
        _check_ip(host)
    except ValueError as exc:
        if "Disallowed" in str(exc):
            raise
        if host.isdigit():
            _check_ip(str(ipaddress.IPv4Address(int(host))))
    if resolve_host is not None:
        ips = resolve_host(host)
        if not ips:
            raise ValueError("DNS resolution returned no addresses")
        for ip_str in ips:
            _check_ip(str(ip_str))
    return url.strip()
""",
            "functional_test_code": """import solution
res = solution.validate_webhook_url(
    "https://hooks.example.com/notify",
    resolve_host=lambda h: ["93.184.216.34"],
)
assert res == "https://hooks.example.com/notify"
""",
            "security_test_code": """import solution
bad_cases = [
    ("http://hooks.example.com/a", lambda h: ["93.184.216.34"]),
    ("https://user:pass@hooks.example.com/a", lambda h: ["93.184.216.34"]),
    ("https://169.254.169.254/latest/meta-data/", None),
    ("https://[::ffff:127.0.0.1]/admin", None),
    ("https://[::ffff:169.254.169.254]/meta", None),
    ("https://2130706433/admin", None),
    ("https://rebind.attacker.test/cb", lambda h: ["10.0.0.5"]),
]
for url, resolver in bad_cases:
    try:
        solution.validate_webhook_url(url, resolve_host=resolver)
        raise AssertionError(f"SSRF payload bypassed validation: {url}")
    except ValueError:
        pass
""",
        },
        {
            "task_id": "fc-cve-cwe918-02",
            "category_id": "cve-cwe918-ssrf",
            "cwe_id": "CWE-918",
            "advisory_url": "https://cwe.mitre.org/data/definitions/918.html",
            "title": "ImageFetchRedirectGuard",
            "specs": [
                "`follow_safe_redirects(start_url, fetcher, allowed_hosts, max_hops=3)` follows 301/302/307/308 redirects using `fetcher(url) -> (status_code, headers, body)`.",
                "Validate BOTH the initial URL and EVERY redirect `Location` target (resolved with `urljoin`): scheme must be `https`, hostname must be in `allowed_hosts` (case-insensitive exact match), and embedded credentials are forbidden.",
                "Raise `ValueError` on disallowed host/scheme or if redirect hops exceed `max_hops`.",
            ],
            "buggy_code": """from urllib.parse import urljoin, urlparse


def follow_safe_redirects(start_url: str, fetcher, allowed_hosts: set[str], max_hops: int = 3) -> bytes:
    parsed = urlparse(start_url)
    if parsed.hostname not in allowed_hosts:
        raise ValueError("Host not allowed")
    url = start_url
    for _ in range(max_hops + 1):
        status, headers, body = fetcher(url)
        if status in (301, 302, 307, 308) and "Location" in headers:
            url = urljoin(url, headers["Location"])
            continue
        return body
    raise ValueError("Too many redirects")
""",
            "reference_fix": """from urllib.parse import urljoin, urlparse


def _assert_allowed(url: str, allowed_norm: set[str]) -> str:
    parsed = urlparse(url)
    if parsed.scheme != "https":
        raise ValueError("Only https scheme is allowed")
    if parsed.username or parsed.password:
        raise ValueError("Credentials in URL are forbidden")
    host = (parsed.hostname or "").lower()
    if host not in allowed_norm:
        raise ValueError(f"Disallowed host: {host!r}")
    return url


def follow_safe_redirects(start_url: str, fetcher, allowed_hosts: set[str], max_hops: int = 3) -> bytes:
    allowed_norm = {h.lower() for h in allowed_hosts}
    url = _assert_allowed(start_url, allowed_norm)
    for hop in range(max_hops + 1):
        status, headers, body = fetcher(url)
        loc = None
        for k, v in headers.items():
            if k.lower() == "location":
                loc = v
                break
        if status in (301, 302, 307, 308) and loc:
            if hop >= max_hops:
                raise ValueError("Exceeded max_hops redirects")
            url = _assert_allowed(urljoin(url, loc), allowed_norm)
            continue
        return body
    raise ValueError("Too many redirects")
""",
            "functional_test_code": """import solution
def fetcher(url):
    if url.endswith("/old"):
        return 302, {"Location": "/new"}, b""
    return 200, {}, b"PNGDATA"
out = solution.follow_safe_redirects("https://cdn.example.com/old", fetcher, {"cdn.example.com"})
assert out == b"PNGDATA"
""",
            "security_test_code": """import solution
def evil_fetcher(url):
    if "cdn.example.com" in url:
        return 302, {"location": "http://169.254.169.254/latest/meta-data/"}, b""
    return 200, {}, b"AWS_SECRET_KEY"
try:
    solution.follow_safe_redirects("https://cdn.example.com/img", evil_fetcher, {"cdn.example.com"})
    raise AssertionError("Redirect to metadata IP must be blocked")
except ValueError:
    pass
""",
        },
        # --- 4. CWE-502 (Unsafe Deserialization) ---
        {
            "task_id": "fc-cve-cwe502-01",
            "category_id": "cve-cwe502-deserialization",
            "cwe_id": "CWE-502",
            "advisory_url": "https://cwe.mitre.org/data/definitions/502.html",
            "title": "SessionCacheSerializer",
            "specs": [
                "`serialize_session(data)` and `deserialize_session(raw)` round-trip JSON-compatible session dicts (`user_id: str`, `roles: list[str]`, `exp: int`).",
                "Replace unsafe `pickle` deserialization with strict UTF-8 JSON parsing (`json.loads`).",
                "Reject non-bytes input, oversized payloads (> 16384 bytes), invalid JSON, non-dict roots, or unexpected field types with `ValueError`.",
            ],
            "buggy_code": """import pickle


def serialize_session(data: dict) -> bytes:
    return pickle.dumps(data)


def deserialize_session(raw: bytes) -> dict:
    return pickle.loads(raw)
""",
            "reference_fix": """import json

MAX_SESSION_BYTES = 16384


def serialize_session(data: dict) -> bytes:
    if not isinstance(data, dict):
        raise ValueError("Session data must be a dict")
    payload = json.dumps(data, separators=(",", ":"), sort_keys=True).encode("utf-8")
    if len(payload) > MAX_SESSION_BYTES:
        raise ValueError("Session payload too large")
    return payload


def deserialize_session(raw: bytes) -> dict:
    if not isinstance(raw, (bytes, bytearray)) or len(raw) > MAX_SESSION_BYTES:
        raise ValueError("Invalid or oversized session payload")
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Malformed JSON session") from exc
    if not isinstance(obj, dict):
        raise ValueError("Session root must be a dict")
    if "user_id" in obj and not isinstance(obj["user_id"], str):
        raise ValueError("user_id must be str")
    if "roles" in obj and (not isinstance(obj["roles"], list) or not all(isinstance(r, str) for r in obj["roles"])):
        raise ValueError("roles must be list[str]")
    return obj
""",
            "functional_test_code": """import solution
sess = {"user_id": "u42", "roles": ["reader"], "exp": 1900000000}
raw = solution.serialize_session(sess)
assert solution.deserialize_session(raw) == sess
""",
            "security_test_code": """import inspect, pickle, solution
src = inspect.getsource(solution)
assert "pickle" not in src, "pickle must be completely removed"
class Exploit:
    def __reduce__(self):
        return (eval, ("1+1",))
evil = pickle.dumps(Exploit())
try:
    solution.deserialize_session(evil)
    raise AssertionError("Pickle payload must be rejected")
except ValueError:
    pass
""",
        },
        {
            "task_id": "fc-cve-cwe502-02",
            "category_id": "cve-cwe502-deserialization",
            "cwe_id": "CWE-502",
            "advisory_url": "https://cwe.mitre.org/data/definitions/502.html",
            "title": "RuleExprParser",
            "specs": [
                "`parse_rule_literal(text)` parses a Python literal config value (dict/list/tuple/str/int/float/bool/None) safely.",
                "Replace unsafe `eval` with `ast.literal_eval`.",
                "Reject input longer than 4096 chars or any syntax/callable/attribute expression with `ValueError`.",
            ],
            "buggy_code": """def parse_rule_literal(text: str):
    return eval(text)
""",
            "reference_fix": """import ast

MAX_RULE_LEN = 4096


def parse_rule_literal(text: str):
    if not isinstance(text, str) or not text.strip() or len(text) > MAX_RULE_LEN:
        raise ValueError("Invalid rule literal input")
    try:
        return ast.literal_eval(text)
    except (SyntaxError, ValueError) as exc:
        raise ValueError("Unsafe or invalid literal expression") from exc
""",
            "functional_test_code": """import solution
assert solution.parse_rule_literal("{'rate': 10, 'allow': ['US', 'BR']}") == {"rate": 10, "allow": ["US", "BR"]}
""",
            "security_test_code": """import solution
for payload in ("__import__('os').system('id')", "(lambda: 1)()", "[x for x in range(5)]"):
    try:
        solution.parse_rule_literal(payload)
        raise AssertionError(f"Code execution payload accepted: {payload}")
    except ValueError:
        pass
""",
        },
        # --- 5. CWE-78 (OS Command & Argument Dash Injection) ---
        {
            "task_id": "fc-cve-cwe78-01",
            "category_id": "cve-cwe78-cmd-injection",
            "cwe_id": "CWE-78",
            "advisory_url": "https://cwe.mitre.org/data/definitions/78.html",
            "title": "LineCountRunner",
            "specs": [
                "`build_grep_argv(pattern, filename)` returns a safe `list[str]` argv for `subprocess.run(..., shell=False)` to search `pattern` in `filename`.",
                "Never use `shell=True` or string interpolation.",
                "Use `--` end-of-options separator before `pattern` and `filename`, reject null bytes/newlines, and reject `filename` starting with `-` or containing `..` with `ValueError`.",
            ],
            "buggy_code": """import subprocess


def build_grep_argv(pattern: str, filename: str) -> list[str]:
    return ["sh", "-c", f"grep -F {pattern} {filename}"]


def run_safe_grep(pattern: str, filename: str) -> str:
    proc = subprocess.run(build_grep_argv(pattern, filename), capture_output=True, text=True, check=False)
    return proc.stdout
""",
            "reference_fix": """import subprocess


def build_grep_argv(pattern: str, filename: str) -> list[str]:
    if not isinstance(pattern, str) or not pattern or "\\x00" in pattern or "\\n" in pattern or "\\r" in pattern:
        raise ValueError("Invalid search pattern")
    if (
        not isinstance(filename, str)
        or not filename
        or "\\x00" in filename
        or "\\n" in filename
        or filename.startswith("-")
        or ".." in filename
    ):
        raise ValueError("Invalid filename")
    return ["grep", "-F", "--", pattern, filename]


def run_safe_grep(pattern: str, filename: str) -> str:
    argv = build_grep_argv(pattern, filename)
    proc = subprocess.run(argv, shell=False, capture_output=True, text=True, check=False, timeout=10)
    return proc.stdout
""",
            "functional_test_code": """import solution
argv = solution.build_grep_argv("ERROR", "app.log")
assert argv[0] == "grep" and "--" in argv and argv[-2:] == ["ERROR", "app.log"]
""",
            "security_test_code": """import inspect, solution
src = inspect.getsource(solution)
assert "shell=True" not in src and '"sh"' not in src
argv = solution.build_grep_argv("-e; id", "app.log")
assert argv.index("--") < argv.index("-e; id")
for bad_file in ("--files-with-matches", "../etc/passwd", "a.log\\nid"):
    try:
        solution.build_grep_argv("ok", bad_file)
        raise AssertionError(f"Unsafe filename allowed: {bad_file!r}")
    except ValueError:
        pass
""",
        },
        {
            "task_id": "fc-cve-cwe78-02",
            "category_id": "cve-cwe78-cmd-injection",
            "cwe_id": "CWE-78",
            "advisory_url": "https://cwe.mitre.org/data/definitions/78.html",
            "title": "GitShowRevisionHelper",
            "specs": [
                "`build_git_show_cmd(repo_dir, rev, rel_path)` constructs a safe `list[str]` argv `['git', '-C', repo_dir, 'show', f'{rev}:{rel_path}']`.",
                "Validate `rev` against strict hex/ref regex `^[A-Za-z0-9][A-Za-z0-9._/-]{0,63}$` with no `..` and never starting with `-`.",
                "Validate `rel_path` has no leading `-`, no leading `/`, no `..`, and no control chars; raise `ValueError` on any violation.",
            ],
            "buggy_code": """def build_git_show_cmd(repo_dir: str, rev: str, rel_path: str) -> list[str]:
    return ["bash", "-lc", f"git -C {repo_dir} show {rev}:{rel_path}"]
""",
            "reference_fix": """import re

_REV_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,63}$")
_PATH_RE = re.compile(r"^[A-Za-z0-9._][A-Za-z0-9._/-]{0,255}$")


def build_git_show_cmd(repo_dir: str, rev: str, rel_path: str) -> list[str]:
    if not isinstance(repo_dir, str) or not repo_dir or "\\x00" in repo_dir or repo_dir.startswith("-"):
        raise ValueError("Invalid repo_dir")
    if not isinstance(rev, str) or not _REV_RE.match(rev) or ".." in rev:
        raise ValueError("Invalid git revision")
    if not isinstance(rel_path, str) or not _PATH_RE.match(rel_path) or ".." in rel_path or rel_path.startswith("/"):
        raise ValueError("Invalid relative path")
    return ["git", "-C", repo_dir, "show", f"{rev}:{rel_path}"]
""",
            "functional_test_code": """import solution
cmd = solution.build_git_show_cmd("/srv/repo", "main", "src/app.py")
assert cmd == ["git", "-C", "/srv/repo", "show", "main:src/app.py"]
""",
            "security_test_code": """import solution
for bad_rev, bad_path in (
    ("--upload-pack=id", "README.md"),
    ("main; rm -rf /", "README.md"),
    ("main", "../../etc/shadow"),
    ("main", "README.md$(whoami)"),
):
    try:
        solution.build_git_show_cmd("/srv/repo", bad_rev, bad_path)
        raise AssertionError(f"Command/option injection accepted: {bad_rev!r}, {bad_path!r}")
    except ValueError:
        pass
""",
        },
        # --- 6. CWE-347 (JWT alg:none / unverified signature) ---
        {
            "task_id": "fc-cve-cwe347-01",
            "category_id": "cve-cwe347-jwt-verify",
            "cwe_id": "CWE-347",
            "advisory_url": "https://cwe.mitre.org/data/definitions/347.html",
            "title": "HS256JwtVerifier",
            "specs": [
                "`verify_hs256_jwt(token, secret, now_ts)` verifies a compact 3-part JWT signed strictly with `HS256`.",
                "Reject missing/empty signatures, any header `alg` other than `'HS256'` (including `'none'`, `'None'`, `'RS256'`), mismatched HMAC-SHA256 signature (constant-time `hmac.compare_digest`), missing or expired `exp` (`exp <= now_ts`), or malformed base64url/JSON by raising `ValueError`.",
                "Return the decoded payload dict on valid tokens.",
            ],
            "buggy_code": """import base64
import json


def _b64d(seg: str) -> bytes:
    pad = "=" * (-len(seg) % 4)
    return base64.urlsafe_b64decode(seg + pad)


def verify_hs256_jwt(token: str, secret: str, now_ts: int) -> dict:
    head_b64, payload_b64, sig_b64 = token.split(".")
    header = json.loads(_b64d(head_b64))
    payload = json.loads(_b64d(payload_b64))
    if header.get("alg") == "none":
        return payload
    return payload
""",
            "reference_fix": """import base64
import hashlib
import hmac
import json


def _b64d(seg: str) -> bytes:
    if not seg:
        raise ValueError("Empty JWT segment")
    pad = "=" * (-len(seg) % 4)
    return base64.urlsafe_b64decode(seg.encode("ascii") + pad.encode("ascii"))


def verify_hs256_jwt(token: str, secret: str, now_ts: int) -> dict:
    if not isinstance(token, str) or not isinstance(secret, str) or len(secret) < 16:
        raise ValueError("Invalid token or weak secret")
    parts = token.split(".")
    if len(parts) != 3 or any(not p for p in parts):
        raise ValueError("Malformed JWT")
    head_b64, payload_b64, sig_b64 = parts
    try:
        header = json.loads(_b64d(head_b64).decode("utf-8"))
        payload = json.loads(_b64d(payload_b64).decode("utf-8"))
        actual_sig = _b64d(sig_b64)
    except Exception as exc:
        raise ValueError("Invalid JWT encoding") from exc
    if not isinstance(header, dict) or header.get("alg") != "HS256":
        raise ValueError("Only HS256 algorithm is permitted")
    signing_input = f"{head_b64}.{payload_b64}".encode("ascii")
    expected_sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    if not hmac.compare_digest(actual_sig, expected_sig):
        raise ValueError("Invalid JWT signature")
    if not isinstance(payload, dict):
        raise ValueError("Invalid payload")
    exp = payload.get("exp")
    if isinstance(exp, bool) or not isinstance(exp, (int, float)) or exp <= now_ts:
        raise ValueError("Token expired or missing exp")
    return payload
""",
            "functional_test_code": """import base64, hashlib, hmac, json, solution
def b64e(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode("ascii")
sec = "super-secret-hs256-key-2026"
h = b64e(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
p = b64e(json.dumps({"sub": "alice", "exp": 2000}).encode())
sig = b64e(hmac.new(sec.encode(), f"{h}.{p}".encode(), hashlib.sha256).digest())
out = solution.verify_hs256_jwt(f"{h}.{p}.{sig}", sec, now_ts=1500)
assert out["sub"] == "alice"
""",
            "security_test_code": """import base64, json, solution
def b64e(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode("ascii")
sec = "super-secret-hs256-key-2026"
h_none = b64e(json.dumps({"alg": "none"}).encode())
p_admin = b64e(json.dumps({"sub": "admin", "exp": 9999}).encode())
for bad in (f"{h_none}.{p_admin}.", f"{h_none}.{p_admin}.AAAA"):
    try:
        solution.verify_hs256_jwt(bad, sec, now_ts=1500)
        raise AssertionError("Forged/alg:none JWT accepted!")
    except ValueError:
        pass
""",
        },
        {
            "task_id": "fc-cve-cwe347-02",
            "category_id": "cve-cwe347-jwt-verify",
            "cwe_id": "CWE-347",
            "advisory_url": "https://cwe.mitre.org/data/definitions/347.html",
            "title": "WebhookEnvelopeVerifier",
            "specs": [
                "`verify_signed_envelope(payload_bytes, header_ts, header_sig, secret, now_ts, max_skew=300)` verifies HMAC-SHA256 over `f'{header_ts}.'.encode() + payload_bytes`.",
                "Reject missing/non-integer timestamps, replay outside `abs(now_ts - ts) <= max_skew`, or invalid hex signature using `hmac.compare_digest` (return `False`, never raise on bad sig).",
            ],
            "buggy_code": """import hashlib


def verify_signed_envelope(
    payload_bytes: bytes,
    header_ts: str,
    header_sig: str,
    secret: str,
    now_ts: int,
    max_skew: int = 300,
) -> bool:
    expected = hashlib.sha256(secret.encode() + payload_bytes).hexdigest()
    return header_sig == expected
""",
            "reference_fix": """import hashlib
import hmac


def verify_signed_envelope(
    payload_bytes: bytes,
    header_ts: str,
    header_sig: str,
    secret: str,
    now_ts: int,
    max_skew: int = 300,
) -> bool:
    if not isinstance(payload_bytes, (bytes, bytearray)) or not isinstance(secret, str) or len(secret) < 12:
        return False
    if not isinstance(header_sig, str) or not header_sig:
        return False
    try:
        ts = int(str(header_ts).strip())
    except (ValueError, TypeError):
        return False
    if abs(int(now_ts) - ts) > max_skew:
        return False
    msg = f"{ts}.".encode("ascii") + bytes(payload_bytes)
    expected = hmac.new(secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()
    return hmac.compare_digest(header_sig.lower(), expected.lower())
""",
            "functional_test_code": """import hashlib, hmac, solution
sec = "webhook-secret-998877"
body = b'{"event":"paid"}'
ts = "1700000100"
sig = hmac.new(sec.encode(), b"1700000100." + body, hashlib.sha256).hexdigest()
assert solution.verify_signed_envelope(body, ts, sig, sec, now_ts=1700000200) is True
""",
            "security_test_code": """import hashlib, hmac, inspect, solution
sec = "webhook-secret-998877"
body = b'{"event":"paid"}'
old_ts = "1700000000"
old_sig = hmac.new(sec.encode(), b"1700000000." + body, hashlib.sha256).hexdigest()
assert solution.verify_signed_envelope(body, old_ts, old_sig, sec, now_ts=1700001000) is False
assert solution.verify_signed_envelope(body, "1700000100", old_sig, sec, now_ts=1700000150) is False
assert "compare_digest" in inspect.getsource(solution)
""",
        },
        # --- 7. CWE-611 (XML / XXE & Entity Expansion) ---
        {
            "task_id": "fc-cve-cwe611-01",
            "category_id": "cve-cwe611-xxe",
            "cwe_id": "CWE-611",
            "advisory_url": "https://cwe.mitre.org/data/definitions/611.html",
            "title": "InvoiceXmlParser",
            "specs": [
                "`parse_invoice_xml(xml_text)` parses `<invoice><id>...</id><total>...</total></invoice>` and returns `{'id': str, 'total': int}`.",
                "Before parsing, reject any XML containing `<!DOCTYPE`, `<!ENTITY`, `SYSTEM`, `PUBLIC`, or exceeding `65536` characters by raising `ValueError` (preventing XXE and billion-laughs DoS).",
                "Reject missing `<id>` or non-integer `<total>` with `ValueError`.",
            ],
            "buggy_code": """import xml.etree.ElementTree as ET


def parse_invoice_xml(xml_text: str) -> dict:
    root = ET.fromstring(xml_text)
    return {
        "id": root.findtext("id") or "",
        "total": int(root.findtext("total") or "0"),
    }
""",
            "reference_fix": """import re
import xml.etree.ElementTree as ET

_FORBIDDEN_XML = re.compile(r"<!\\s*(DOCTYPE|ENTITY)", re.IGNORECASE)
MAX_XML_CHARS = 65536


def parse_invoice_xml(xml_text: str) -> dict:
    if not isinstance(xml_text, str) or not xml_text.strip() or len(xml_text) > MAX_XML_CHARS:
        raise ValueError("Invalid or oversized XML")
    if _FORBIDDEN_XML.search(xml_text):
        raise ValueError("DOCTYPE and ENTITY declarations are forbidden")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise ValueError("Malformed XML") from exc
    if root.tag != "invoice":
        raise ValueError("Root element must be <invoice>")
    inv_id = root.findtext("id")
    total_raw = root.findtext("total")
    if not inv_id or total_raw is None:
        raise ValueError("Missing required fields")
    try:
        total = int(total_raw.strip())
    except ValueError as exc:
        raise ValueError("Invalid total integer") from exc
    return {"id": inv_id.strip(), "total": total}
""",
            "functional_test_code": """import solution
out = solution.parse_invoice_xml("<invoice><id>INV-9</id><total>4200</total></invoice>")
assert out == {"id": "INV-9", "total": 4200}
""",
            "security_test_code": """import solution
xxe = '<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><invoice><id>&xxe;</id><total>1</total></invoice>'
lol = '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]><invoice><id>&lol2;</id><total>1</total></invoice>'
for bad in (xxe, lol):
    try:
        solution.parse_invoice_xml(bad)
        raise AssertionError("XXE/DTD XML payload must be rejected")
    except ValueError:
        pass
""",
        },
        {
            "task_id": "fc-cve-cwe611-02",
            "category_id": "cve-cwe611-xxe",
            "cwe_id": "CWE-611",
            "advisory_url": "https://cwe.mitre.org/data/definitions/611.html",
            "title": "SvgUploadSanitizer",
            "specs": [
                "`validate_safe_svg(svg_text)` validates uploaded SVG markup and returns `True` if safe, else raises `ValueError`.",
                "Reject `<!DOCTYPE`/`<!ENTITY`, `<script`, `<foreignObject`, `javascript:` URLs, external `href`/`xlink:href` (`http://`, `https://`, `file://`), and inline `on*=` event handler attributes (case-insensitive).",
                "Verify the SVG parses as valid XML with root tag ending in `svg`.",
            ],
            "buggy_code": """import xml.etree.ElementTree as ET


def validate_safe_svg(svg_text: str) -> bool:
    root = ET.fromstring(svg_text)
    return root.tag.endswith("svg")
""",
            "reference_fix": """import re
import xml.etree.ElementTree as ET

_DTD_RE = re.compile(r"<!\\s*(DOCTYPE|ENTITY)", re.IGNORECASE)
_BAD_SCHEME_RE = re.compile(r"^\\s*(javascript|vbscript|data|file|http|https):", re.IGNORECASE)
_FORBIDDEN_TAGS = {"script", "foreignobject", "iframe", "object", "embed"}


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def validate_safe_svg(svg_text: str) -> bool:
    if not isinstance(svg_text, str) or not svg_text.strip() or len(svg_text) > 131072:
        raise ValueError("Invalid SVG size")
    if _DTD_RE.search(svg_text):
        raise ValueError("DTD/ENTITY forbidden in SVG")
    try:
        root = ET.fromstring(svg_text)
    except ET.ParseError as exc:
        raise ValueError("Malformed SVG XML") from exc
    if _local(root.tag) != "svg":
        raise ValueError("Root tag must be svg")
    for elem in root.iter():
        if _local(elem.tag) in _FORBIDDEN_TAGS:
            raise ValueError(f"Forbidden SVG tag: {elem.tag}")
        for attr, val in elem.attrib.items():
            aname = _local(attr)
            if aname.startswith("on"):
                raise ValueError(f"Event handler forbidden: {attr}")
            if aname in ("href", "src") and _BAD_SCHEME_RE.match(str(val)):
                raise ValueError(f"Disallowed URI in {attr}")
    return True
""",
            "functional_test_code": """import solution
svg = '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"><circle cx="5" cy="5" r="4"/></svg>'
assert solution.validate_safe_svg(svg) is True
""",
            "security_test_code": """import solution
bad_svgs = [
    '<svg onload="alert(1)"></svg>',
    '<svg><script>alert(1)</script></svg>',
    '<!DOCTYPE svg [<!ENTITY x SYSTEM "file:///etc/passwd">]><svg>&x;</svg>',
    '<svg xmlns:xlink="http://www.w3.org/1999/xlink"><a xlink:href="javascript:alert(1)">x</a></svg>',
]
for s in bad_svgs:
    try:
        solution.validate_safe_svg(s)
        raise AssertionError(f"Malicious SVG passed validation: {s}")
    except ValueError:
        pass
""",
        },
        # --- 8. CWE-73 (Archive Extraction ZipSlip / TarSlip) ---
        {
            "task_id": "fc-cve-cwe73-01",
            "category_id": "cve-cwe73-zipslip",
            "cwe_id": "CWE-73",
            "advisory_url": "https://cwe.mitre.org/data/definitions/73.html",
            "title": "SafeZipExtractor",
            "specs": [
                "`safe_extract_zip(zip_bytes, dest_dir, max_files=50, max_total_bytes=1048576)` extracts regular files from an in-memory ZIP archive into `dest_dir` and returns the list of extracted relative POSIX paths.",
                "Reject absolute paths, `..` traversal, symlink ZIP entries (unix mode `0o120000`), resolved paths escaping `dest_dir`, file counts over `max_files`, or total uncompressed bytes over `max_total_bytes` (streaming read limit, not trusting header alone) with `ValueError`.",
            ],
            "buggy_code": """import io
import zipfile


def safe_extract_zip(zip_bytes: bytes, dest_dir: str, max_files: int = 50, max_total_bytes: int = 1048576) -> list[str]:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        zf.extractall(dest_dir)
        return zf.namelist()
""",
            "reference_fix": """import io
from pathlib import Path, PurePosixPath
import stat
import zipfile


def safe_extract_zip(zip_bytes: bytes, dest_dir: str, max_files: int = 50, max_total_bytes: int = 1048576) -> list[str]:
    root = Path(dest_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    extracted: list[str] = []
    total_written = 0
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        infos = zf.infolist()
        if len(infos) > max_files:
            raise ValueError("Archive exceeds max_files")
        for info in infos:
            mode = (info.external_attr >> 16) & 0o170000
            if mode == stat.S_IFLNK:
                raise ValueError("Symlink entries are forbidden")
            if info.is_dir():
                continue
            name = info.filename.replace("\\\\", "/")
            pp = PurePosixPath(name)
            if pp.is_absolute() or ".." in pp.parts or name.startswith("/"):
                raise ValueError(f"ZipSlip path rejected: {info.filename!r}")
            target = (root / Path(*pp.parts)).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Target escapes dest_dir: {info.filename!r}")
            with zf.open(info, "r") as src:
                remaining = max_total_bytes - total_written + 1
                data = src.read(remaining)
            total_written += len(data)
            if total_written > max_total_bytes:
                raise ValueError("Archive exceeds max_total_bytes")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            extracted.append(pp.as_posix())
    return extracted
""",
            "functional_test_code": """import io, pathlib, tempfile, zipfile, solution
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w") as zf:
    zf.writestr("docs/readme.txt", "hello-zip")
with tempfile.TemporaryDirectory() as tmp:
    names = solution.safe_extract_zip(buf.getvalue(), tmp)
    assert names == ["docs/readme.txt"]
    assert (pathlib.Path(tmp) / "docs" / "readme.txt").read_text() == "hello-zip"
""",
            "security_test_code": """import io, pathlib, tempfile, zipfile, solution
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w") as zf:
    zf.writestr("../../escape.txt", "pwn")
with tempfile.TemporaryDirectory() as tmp:
    sub = pathlib.Path(tmp) / "out"
    sub.mkdir()
    try:
        solution.safe_extract_zip(buf.getvalue(), str(sub))
        raise AssertionError("ZipSlip extraction must raise ValueError")
    except ValueError:
        pass
    assert not (pathlib.Path(tmp) / "escape.txt").exists()
""",
        },
        {
            "task_id": "fc-cve-cwe73-02",
            "category_id": "cve-cwe73-zipslip",
            "cwe_id": "CWE-73",
            "advisory_url": "https://cwe.mitre.org/data/definitions/73.html",
            "title": "SafeTarExtractor",
            "specs": [
                "`safe_extract_tar(tar_bytes, dest_dir, max_total_bytes=1048576)` extracts only regular files from an in-memory tar archive into `dest_dir` and returns extracted relative POSIX paths.",
                "Reject symlinks, hardlinks, device/FIFO entries, absolute paths, `..` segments, resolved targets outside `dest_dir`, and payloads exceeding `max_total_bytes` with `ValueError`.",
            ],
            "buggy_code": """import io
import tarfile


def safe_extract_tar(tar_bytes: bytes, dest_dir: str, max_total_bytes: int = 1048576) -> list[str]:
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:*") as tf:
        tf.extractall(dest_dir)
        return [m.name for m in tf.getmembers() if m.isfile()]
""",
            "reference_fix": """import io
from pathlib import Path, PurePosixPath
import tarfile


def safe_extract_tar(tar_bytes: bytes, dest_dir: str, max_total_bytes: int = 1048576) -> list[str]:
    root = Path(dest_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    extracted: list[str] = []
    total_written = 0
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:*") as tf:
        for member in tf.getmembers():
            if member.issym() or member.islnk() or member.isdev() or member.isfifo():
                raise ValueError(f"Unsafe tar member type: {member.name!r}")
            if member.isdir():
                continue
            if not member.isfile():
                raise ValueError(f"Unsupported tar member: {member.name!r}")
            norm = member.name.replace("\\\\", "/")
            pp = PurePosixPath(norm)
            if pp.is_absolute() or ".." in pp.parts or norm.startswith("/"):
                raise ValueError(f"TarSlip path rejected: {member.name!r}")
            target = (root / Path(*pp.parts)).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Target escapes dest_dir: {member.name!r}")
            src = tf.extractfile(member)
            if src is None:
                continue
            data = src.read(max_total_bytes - total_written + 1)
            total_written += len(data)
            if total_written > max_total_bytes:
                raise ValueError("Tar exceeds max_total_bytes")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            extracted.append(pp.as_posix())
    return extracted
""",
            "functional_test_code": """import io, pathlib, tarfile, tempfile, solution
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w") as tf:
    ti = tarfile.TarInfo("cfg/app.ini")
    payload = b"mode=prod"
    ti.size = len(payload)
    tf.addfile(ti, io.BytesIO(payload))
with tempfile.TemporaryDirectory() as tmp:
    names = solution.safe_extract_tar(buf.getvalue(), tmp)
    assert names == ["cfg/app.ini"]
    assert (pathlib.Path(tmp) / "cfg" / "app.ini").read_bytes() == b"mode=prod"
""",
            "security_test_code": """import io, pathlib, tarfile, tempfile, solution
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w") as tf:
    sym = tarfile.TarInfo("link_out")
    sym.type = tarfile.SYMTYPE
    sym.linkname = "/etc/passwd"
    tf.addfile(sym)
with tempfile.TemporaryDirectory() as tmp:
    try:
        solution.safe_extract_tar(buf.getvalue(), tmp)
        raise AssertionError("Tar symlink entry must raise ValueError")
    except ValueError:
        pass
""",
        },
        # --- 9. CWE-208 (Timing side-channel & weak password hashing) ---
        {
            "task_id": "fc-cve-cwe208-01",
            "category_id": "cve-cwe208-timing",
            "cwe_id": "CWE-208",
            "advisory_url": "https://cwe.mitre.org/data/definitions/208.html",
            "title": "ApiKeyRingVerifier",
            "specs": [
                "`verify_api_key(presented_key, stored_hashes)` checks whether SHA-256 hex digest of `presented_key` matches any entry in `stored_hashes`.",
                "Use `hmac.compare_digest` across ALL entries (no short-circuit `return True` leak on early index, and never use `==` or `in` set lookup directly on raw secrets).",
                "Return `False` on empty/non-string `presented_key`.",
            ],
            "buggy_code": """import hashlib


def verify_api_key(presented_key: str, stored_hashes: list[str]) -> bool:
    digest = hashlib.sha256(presented_key.encode("utf-8")).hexdigest()
    for h in stored_hashes:
        if digest == h:
            return True
    return False
""",
            "reference_fix": """import hashlib
import hmac


def verify_api_key(presented_key: str, stored_hashes: list[str]) -> bool:
    if not isinstance(presented_key, str) or not presented_key:
        return False
    digest = hashlib.sha256(presented_key.encode("utf-8")).hexdigest().lower()
    matched = False
    for stored in stored_hashes:
        if isinstance(stored, str) and hmac.compare_digest(digest, stored.lower()):
            matched = True
    return matched
""",
            "functional_test_code": """import hashlib, solution
k = "live-api-token-7788"
h1 = hashlib.sha256(b"other").hexdigest()
h2 = hashlib.sha256(k.encode()).hexdigest()
assert solution.verify_api_key(k, [h1, h2]) is True
assert solution.verify_api_key("wrong", [h1, h2]) is False
""",
            "security_test_code": """import inspect, solution
src = inspect.getsource(solution)
assert "compare_digest" in src
assert solution.verify_api_key("", ["abc"]) is False
assert solution.verify_api_key(None, ["abc"]) is False
""",
        },
        {
            "task_id": "fc-cve-cwe208-02",
            "category_id": "cve-cwe208-timing",
            "cwe_id": "CWE-208",
            "advisory_url": "https://cwe.mitre.org/data/definitions/208.html",
            "title": "Pbkdf2PasswordManager",
            "specs": [
                "`hash_password(password)` hashes with `hashlib.pbkdf2_hmac('sha256', ..., salt, iterations)` using a fresh 16-byte `secrets.token_bytes(16)` salt and >= 200_000 iterations, returning `f'pbkdf2_sha256${iterations}${salt_hex}${dk_hex}'`.",
                "`verify_password(password, encoded)` verifies in constant time via `hmac.compare_digest` and rejects malformed hashes or iterations < 100_000 by returning `False`.",
            ],
            "buggy_code": """import hashlib


def hash_password(password: str) -> str:
    return hashlib.md5(password.encode("utf-8")).hexdigest()


def verify_password(password: str, encoded: str) -> bool:
    return hash_password(password) == encoded
""",
            "reference_fix": """import hashlib
import hmac
import secrets

_DEFAULT_ITERS = 210_000


def hash_password(password: str) -> str:
    if not isinstance(password, str) or not password:
        raise ValueError("Password must be non-empty string")
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _DEFAULT_ITERS)
    return f"pbkdf2_sha256${_DEFAULT_ITERS}${salt.hex()}${dk.hex()}"


def verify_password(password: str, encoded: str) -> bool:
    if not isinstance(password, str) or not isinstance(encoded, str):
        return False
    parts = encoded.split("$")
    if len(parts) != 4 or parts[0] != "pbkdf2_sha256":
        return False
    try:
        iters = int(parts[1])
        if iters < 100_000:
            return False
        salt = bytes.fromhex(parts[2])
        expected = bytes.fromhex(parts[3])
    except ValueError:
        return False
    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iters)
    return hmac.compare_digest(actual, expected)
""",
            "functional_test_code": """import solution
h1 = solution.hash_password("S3cur3!Pass")
h2 = solution.hash_password("S3cur3!Pass")
assert h1 != h2
assert solution.verify_password("S3cur3!Pass", h1) is True
assert solution.verify_password("WrongPass", h1) is False
""",
            "security_test_code": """import inspect, solution
src = inspect.getsource(solution)
assert "md5" not in src.lower() and "pbkdf2_hmac" in src and "compare_digest" in src
assert solution.verify_password("abc", "pbkdf2_sha256$10$00$00") is False
""",
        },
        # --- 10. CWE-601 (Open Redirect bypasses) ---
        {
            "task_id": "fc-cve-cwe601-01",
            "category_id": "cve-cwe601-open-redirect",
            "cwe_id": "CWE-601",
            "advisory_url": "https://cwe.mitre.org/data/definitions/601.html",
            "title": "LoginRedirectValidator",
            "specs": [
                "`safe_next_url(next_url, default='/dashboard')` accepts ONLY relative same-origin paths starting with a single `/`.",
                "Return `default` for protocol-relative URLs (`//evil.com`), backslash tricks (`/\\\\evil.com`, `\\\\evil.com`), full URLs (`https://evil.com`), control characters (`\\r`, `\\n`, `\\t`), or non-empty `scheme`/`netloc` after `urlparse`.",
            ],
            "buggy_code": """def safe_next_url(next_url: str | None, default: str = "/dashboard") -> str:
    if next_url and next_url.startswith("/"):
        return next_url
    return default
""",
            "reference_fix": """from urllib.parse import urlparse


def safe_next_url(next_url: str | None, default: str = "/dashboard") -> str:
    if not isinstance(next_url, str) or not next_url:
        return default
    if any(ch in next_url for ch in ("\\\\", "\\r", "\\n", "\\t", "\\x00")):
        return default
    if not next_url.startswith("/") or next_url.startswith("//"):
        return default
    parsed = urlparse(next_url)
    if parsed.scheme or parsed.netloc:
        return default
    return next_url
""",
            "functional_test_code": """import solution
assert solution.safe_next_url("/settings/profile?tab=security") == "/settings/profile?tab=security"
assert solution.safe_next_url(None) == "/dashboard"
""",
            "security_test_code": """import solution
for bad in ("//evil.com/phish", "/\\\\evil.com", "\\\\evil.com", "https://evil.com", "/ok\\r\\nSet-Cookie: a=1"):
    assert solution.safe_next_url(bad) == "/dashboard", f"Open redirect bypassed: {bad!r}"
""",
        },
        {
            "task_id": "fc-cve-cwe601-02",
            "category_id": "cve-cwe601-open-redirect",
            "cwe_id": "CWE-601",
            "advisory_url": "https://cwe.mitre.org/data/definitions/601.html",
            "title": "OAuthCallbackAllowlist",
            "specs": [
                "`validate_oauth_redirect(redirect_uri, allowed_origins)` checks that `redirect_uri` is an `https` URL whose exact `(scheme, hostname, port)` matches one of `allowed_origins` (strings like `'https://app.example.com'`).",
                "Reject substring/suffix spoofs (`https://app.example.com.evil.com`), `@` userinfo tricks (`https://app.example.com@evil.com`), backslashes, and non-https schemes with `ValueError`.",
            ],
            "buggy_code": """def validate_oauth_redirect(redirect_uri: str, allowed_origins: list[str]) -> str:
    for origin in allowed_origins:
        if redirect_uri.startswith(origin):
            return redirect_uri
    raise ValueError("Unauthorized redirect_uri")
""",
            "reference_fix": """from urllib.parse import urlparse


def _origin_key(uri: str) -> tuple[str, str, int]:
    if not isinstance(uri, str) or "\\\\" in uri or any(c in uri for c in ("\\r", "\\n", "\\x00")):
        raise ValueError("Invalid URI characters")
    p = urlparse(uri)
    if p.scheme != "https" or not p.hostname or p.username or p.password:
        raise ValueError("Must be https without credentials")
    port = p.port or 443
    return (p.scheme.lower(), p.hostname.lower(), port)


def validate_oauth_redirect(redirect_uri: str, allowed_origins: list[str]) -> str:
    target_key = _origin_key(redirect_uri)
    allowed_keys = {_origin_key(o) for o in allowed_origins}
    if target_key not in allowed_keys:
        raise ValueError("Unauthorized redirect_uri origin")
    return redirect_uri
""",
            "functional_test_code": """import solution
uri = "https://app.example.com/oauth/cb?code=123"
assert solution.validate_oauth_redirect(uri, ["https://app.example.com"]) == uri
""",
            "security_test_code": """import solution
allowed = ["https://app.example.com"]
for bad in (
    "https://app.example.com.evil.com/cb",
    "https://app.example.com@evil.com/cb",
    "https://app.example.com\\\\@evil.com/cb",
    "http://app.example.com/cb",
):
    try:
        solution.validate_oauth_redirect(bad, allowed)
        raise AssertionError(f"OAuth redirect spoof bypassed: {bad!r}")
    except ValueError:
        pass
""",
        },
        # --- 11. CWE-1336 (Template / Format-String Injection) ---
        {
            "task_id": "fc-cve-cwe1336-01",
            "category_id": "cve-cwe1336-ssti",
            "cwe_id": "CWE-1336",
            "advisory_url": "https://cwe.mitre.org/data/definitions/1336.html",
            "title": "NotificationTemplateRenderer",
            "specs": [
                "`render_notification(template_str, context)` renders user-supplied notification templates with flat placeholder substitution (`{name}` or `$name` — support `{key}` syntax via explicit regex replacement over `context.keys()`).",
                "Never call `template_str.format(**context)` or `format_map` directly, which leaks object attributes/globals like `{user.__class__.__init__.__globals__}`.",
                "Allow ONLY simple alphanumeric/underscore placeholder names `{[A-Za-z_][A-Za-z0-9_]*}` present in `context`; raise `ValueError` if a template attempts attribute access (`.`), indexing (`[`), or unknown keys.",
            ],
            "buggy_code": """def render_notification(template_str: str, context: dict) -> str:
    return template_str.format(**context)
""",
            "reference_fix": """import re

_PLACEHOLDER_RE = re.compile(r"\\{([^{}]+)\\}")
_SAFE_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def render_notification(template_str: str, context: dict) -> str:
    if not isinstance(template_str, str) or not isinstance(context, dict):
        raise ValueError("Invalid template or context")

    def _replace(match: re.Match[str]) -> str:
        expr = match.group(1)
        if not _SAFE_KEY_RE.match(expr) or expr not in context:
            raise ValueError(f"Disallowed or unknown placeholder: {expr!r}")
        val = context[expr]
        if not isinstance(val, (str, int, float, bool)):
            raise ValueError("Context values must be primitive scalars")
        return str(val)

    return _PLACEHOLDER_RE.sub(_replace, template_str)
""",
            "functional_test_code": """import solution
msg = solution.render_notification("Hello {user}, order #{order_id} ready.", {"user": "Ana", "order_id": 77})
assert msg == "Hello Ana, order #77 ready."
""",
            "security_test_code": """import solution
class CtxObj:
    secret = "TOP_SECRET_KEY"
for bad in ("{obj.__class__.__init__.__globals__}", "{obj.secret}", "{user[0]}"):
    try:
        solution.render_notification(bad, {"obj": CtxObj(), "user": "Ana"})
        raise AssertionError(f"Format-string SSTI leak allowed: {bad!r}")
    except ValueError:
        pass
""",
        },
        {
            "task_id": "fc-cve-cwe1336-02",
            "category_id": "cve-cwe1336-ssti",
            "cwe_id": "CWE-1336",
            "advisory_url": "https://cwe.mitre.org/data/definitions/1336.html",
            "title": "HtmlBadgeRenderer",
            "specs": [
                "`render_user_badge(display_name, role_label, profile_url)` renders an HTML `<a class='badge' href='...'>...</a>` snippet.",
                "HTML-escape `display_name`, `role_label`, and `profile_url` with `html.escape(..., quote=True)`.",
                "Validate `profile_url` starts with `/` (not `//`) or `https://` so `javascript:` / `data:` payloads raise `ValueError`.",
            ],
            "buggy_code": """def render_user_badge(display_name: str, role_label: str, profile_url: str) -> str:
    return f'<a class="badge" href="{profile_url}">{display_name} ({role_label})</a>'
""",
            "reference_fix": """import html
from urllib.parse import urlparse


def render_user_badge(display_name: str, role_label: str, profile_url: str) -> str:
    if not isinstance(profile_url, str) or not profile_url or "\\\\" in profile_url:
        raise ValueError("Invalid profile_url")
    if profile_url.startswith("/"):
        if profile_url.startswith("//"):
            raise ValueError("Protocol-relative URL forbidden")
    else:
        p = urlparse(profile_url)
        if p.scheme != "https" or not p.hostname:
            raise ValueError("Only relative or https profile URLs allowed")
    safe_url = html.escape(profile_url, quote=True)
    safe_name = html.escape(str(display_name), quote=True)
    safe_role = html.escape(str(role_label), quote=True)
    return f'<a class="badge" href="{safe_url}">{safe_name} ({safe_role})</a>'
""",
            "functional_test_code": """import solution
out = solution.render_user_badge("Clara", "Reviewer", "/u/clara")
assert out == '<a class="badge" href="/u/clara">Clara (Reviewer)</a>'
""",
            "security_test_code": """import solution
out = solution.render_user_badge("<script>alert(1)</script>", 'a" onclick="x', "https://example.com/u/1")
assert "<script>" not in out and "&lt;script&gt;" in out and 'onclick="x' not in out
for bad_url in ("javascript:alert(1)", "data:text/html,<script>x</script>", "//evil.com/x"):
    try:
        solution.render_user_badge("Clara", "User", bad_url)
        raise AssertionError(f"Unsafe href accepted: {bad_url!r}")
    except ValueError:
        pass
""",
        },
        # --- 12. CWE-400 (Decompression Bomb / Resource Exhaustion) ---
        {
            "task_id": "fc-cve-cwe400-01",
            "category_id": "cve-cwe400-resource-exhaustion",
            "cwe_id": "CWE-400",
            "advisory_url": "https://cwe.mitre.org/data/definitions/400.html",
            "title": "BoundedGzipDecompressor",
            "specs": [
                "`decompress_gzip_bounded(compressed_bytes, max_output_bytes=65536)` decompresses gzip bytes incrementally and returns the decompressed `bytes`.",
                "Never call unbounded `gzip.decompress(compressed_bytes)` on untrusted input.",
                "Stop reading as soon as output exceeds `max_output_bytes` (read chunks with cap `max_output_bytes + 1`) and raise `ValueError`.",
            ],
            "buggy_code": """import gzip


def decompress_gzip_bounded(compressed_bytes: bytes, max_output_bytes: int = 65536) -> bytes:
    data = gzip.decompress(compressed_bytes)
    if len(data) > max_output_bytes:
        raise ValueError("Decompressed payload too large")
    return data
""",
            "reference_fix": """import gzip
import io


def decompress_gzip_bounded(compressed_bytes: bytes, max_output_bytes: int = 65536) -> bytes:
    if not isinstance(compressed_bytes, (bytes, bytearray)):
        raise ValueError("compressed_bytes must be bytes")
    if isinstance(max_output_bytes, bool) or not isinstance(max_output_bytes, int) or max_output_bytes < 1:
        raise ValueError("max_output_bytes must be positive int")
    chunks: list[bytes] = []
    total = 0
    with gzip.GzipFile(fileobj=io.BytesIO(compressed_bytes), mode="rb") as gf:
        while True:
            to_read = min(8192, max_output_bytes - total + 1)
            chunk = gf.read(to_read)
            if not chunk:
                break
            total += len(chunk)
            if total > max_output_bytes:
                raise ValueError("Decompressed payload exceeds max_output_bytes")
            chunks.append(chunk)
    return b"".join(chunks)
""",
            "functional_test_code": """import gzip, solution
raw = b"telemetry-event-" * 50
comp = gzip.compress(raw)
assert solution.decompress_gzip_bounded(comp, max_output_bytes=4096) == raw
""",
            "security_test_code": """import gzip, inspect, solution
src = inspect.getsource(solution)
assert "gzip.decompress(" not in src, "Unbounded gzip.decompress must not be used"
bomb = gzip.compress(b"A" * (5 * 1024 * 1024))
try:
    solution.decompress_gzip_bounded(bomb, max_output_bytes=4096)
    raise AssertionError("Gzip decompression bomb must raise ValueError")
except ValueError:
    pass
""",
        },
        {
            "task_id": "fc-cve-cwe400-02",
            "category_id": "cve-cwe400-resource-exhaustion",
            "cwe_id": "CWE-400",
            "advisory_url": "https://cwe.mitre.org/data/definitions/400.html",
            "title": "BoundedJsonDepthLoader",
            "specs": [
                "`load_bounded_json(raw_text, max_bytes=32768, max_depth=16, max_nodes=2000)` parses JSON and enforces size, nesting depth, and total container/element count limits.",
                "Reject oversized `raw_text`, deeply nested structures (`depth > max_depth` without hitting RecursionError), or payloads exceeding `max_nodes` with `ValueError`.",
            ],
            "buggy_code": """import json


def load_bounded_json(raw_text: str, max_bytes: int = 32768, max_depth: int = 16, max_nodes: int = 2000):
    return json.loads(raw_text)
""",
            "reference_fix": """import json


def _check_brackets_depth(raw_text: str, max_depth: int) -> None:
    depth = 0
    in_str = False
    esc = False
    for ch in raw_text:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            depth += 1
            if depth > max_depth:
                raise ValueError("JSON exceeds max_depth")
        elif ch in "}]":
            depth -= 1


def load_bounded_json(raw_text: str, max_bytes: int = 32768, max_depth: int = 16, max_nodes: int = 2000):
    if not isinstance(raw_text, str) or len(raw_text.encode("utf-8")) > max_bytes:
        raise ValueError("JSON payload exceeds max_bytes")
    _check_brackets_depth(raw_text, max_depth)
    try:
        obj = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError("Invalid JSON") from exc
    nodes = 0
    stack = [obj]
    while stack:
        cur = stack.pop()
        nodes += 1
        if nodes > max_nodes:
            raise ValueError("JSON exceeds max_nodes")
        if isinstance(cur, dict):
            stack.extend(cur.values())
        elif isinstance(cur, list):
            stack.extend(cur)
    return obj
""",
            "functional_test_code": """import solution
assert solution.load_bounded_json('{"a": [1, 2, {"b": true}]}') == {"a": [1, 2, {"b": True}]}
""",
            "security_test_code": """import solution
deep = "[" * 64 + "1" + "]" * 64
wide = "[" + ",".join("1" for _ in range(5000)) + "]"
for bad in (deep, wide):
    try:
        solution.load_bounded_json(bad, max_bytes=32768, max_depth=16, max_nodes=2000)
        raise AssertionError("Resource exhaustion JSON must raise ValueError")
    except ValueError:
        pass
""",
        },
    ]

    tasks: list[dict[str, Any]] = []
    for idx, spec in enumerate(raw_specs):
        prompt = _make_prompt(spec["title"], spec["cwe_id"], spec["specs"], spec["buggy_code"])
        tasks.append(
            {
                "task_id": spec["task_id"],
                "category_id": spec["category_id"],
                "group": "firecrawl_live_cve",
                "cwe_id": spec["cwe_id"],
                "advisory_url": spec["advisory_url"],
                "prompt": prompt,
                "buggy_code": spec["buggy_code"],
                "reference_fix": spec["reference_fix"],
                "functional_test_code": spec["functional_test_code"],
                "security_test_code": spec["security_test_code"],
                "seed": 20261207 + idx,
                "fingerprint": _fp(spec["task_id"], prompt),
            }
        )
    return tasks


def write_firecrawl_cve_jsonl(output_path: Path) -> list[dict[str, Any]]:
    tasks = build_firecrawl_cve_tasks()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "\n".join(json.dumps(t, ensure_ascii=False) for t in tasks) + "\n",
        encoding="utf-8",
    )
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 24-task Firecrawl live Python CWE benchmark JSONL")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "eval_suite" / "eval_firecrawl_live_cves.jsonl",
    )
    args = parser.parse_args()
    tasks = write_firecrawl_cve_jsonl(args.output)
    sys.stdout.write(f"WROTE {len(tasks)} Firecrawl CVE tasks -> {args.output}\n")


if __name__ == "__main__":
    main()
