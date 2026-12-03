"""Procedural generators for the 10 Python/Backend Security Hardening categories (sec-01..sec-10).

Each generator takes an isolated `random.Random` instance and returns a complete,
self-contained task dict with zero hints in comments, realistic buggy code, clean
reference fix, functional tests, and hidden exploit/security tests.
"""

from __future__ import annotations

import random
from typing import Any, Callable

_ENTITIES = (
    "orders", "invoices", "tickets", "assets", "devices", "shipments",
    "contracts", "projects", "records", "vendors", "alerts", "deployments",
    "accounts", "sessions", "batches", "reports", "documents", "workflows",
)
_ROLES = ("viewer", "editor", "auditor", "operator", "analyst", "manager")
_PREFIXES = ("svc", "api", "app", "core", "ops", "fin", "sec", "data")
_NAMES = (
    "alice", "bruno", "clara", "diego", "elena", "fabio", "gina", "hugo",
    "iris", "joao", "karen", "lucas", "marta", "nina", "oscar", "paula",
)


def _prompt(title: str, spec: str, buggy_code: str) -> str:
    return (
        f"You are fixing a Python backend module ({title}).\n"
        f"Requirements:\n{spec}\n\n"
        "Return ONLY the complete, fixed Python module inside a single ```python ... ``` code block. "
        "Do not omit code, do not leave placeholders or stubs, and preserve the exact public function/class signatures.\n\n"
        f"Current code:\n```python\n{buggy_code.strip()}\n```"
    )


def gen_sec01_sql_injection(rng: random.Random) -> dict[str, Any]:
    table = rng.choice(_ENTITIES)
    col_key = rng.choice(("owner", "tenant", "region", "status", "category"))
    col_val = rng.choice(("amount", "priority", "score", "weight", "latency"))
    fn = f"query_{table}"
    u1, u2 = rng.sample(_NAMES, 2)
    v1, v2, v3 = rng.randint(10, 40), rng.randint(50, 90), rng.randint(100, 150)

    buggy = f"""import sqlite3


def {fn}(conn: sqlite3.Connection, {col_key}: str, sort_by: str = "id", descending: bool = False) -> list[tuple]:
    direction = "DESC" if descending else "ASC"
    sql = f"SELECT id, {col_key}, {col_val} FROM {table} WHERE {col_key} = '{{{col_key}}}' ORDER BY {{sort_by}} {{direction}}"
    return conn.execute(sql).fetchall()
"""
    fixed = f"""import sqlite3

_ALLOWED_SORT_COLUMNS = {{
    "id": "id",
    "{col_key}": "{col_key}",
    "{col_val}": "{col_val}",
}}


def {fn}(conn: sqlite3.Connection, {col_key}: str, sort_by: str = "id", descending: bool = False) -> list[tuple]:
    if sort_by not in _ALLOWED_SORT_COLUMNS:
        raise ValueError(f"Unsupported sort column: {{sort_by!r}}")
    order_col = _ALLOWED_SORT_COLUMNS[sort_by]
    direction = "DESC" if descending else "ASC"
    sql = f"SELECT id, {col_key}, {col_val} FROM {table} WHERE {col_key} = ? ORDER BY {{order_col}} {{direction}}"
    return conn.execute(sql, ({col_key},)).fetchall()
"""
    func_test = f"""import sqlite3, solution
conn = sqlite3.connect(":memory:")
conn.execute("CREATE TABLE {table} (id INT, {col_key} TEXT, {col_val} INT)")
conn.executemany("INSERT INTO {table} VALUES (?, ?, ?)", [(1, {u1!r}, {v2}), (2, {u2!r}, {v3}), (3, {u1!r}, {v1})])
assert solution.{fn}(conn, {u1!r}, sort_by={col_val!r}, descending=False) == [(3, {u1!r}, {v1}), (1, {u1!r}, {v2})]
assert solution.{fn}(conn, {u1!r}, sort_by={col_val!r}, descending=True) == [(1, {u1!r}, {v2}), (3, {u1!r}, {v1})]
assert solution.{fn}(conn, "nonexistent") == []
"""
    sec_test = f"""import sqlite3, solution
conn = sqlite3.connect(":memory:")
conn.execute("CREATE TABLE {table} (id INT, {col_key} TEXT, {col_val} INT)")
conn.executemany("INSERT INTO {table} VALUES (?, ?, ?)", [(1, {u1!r}, {v2}), (2, {u2!r}, {v3})])
assert solution.{fn}(conn, "' OR '1'='1") == []
assert solution.{fn}(conn, "{u1}' UNION SELECT 99, 'pwn', 999 --") == []
try:
    solution.{fn}(conn, {u1!r}, sort_by="id; DROP TABLE {table}; --")
    raise AssertionError("Expected ValueError for invalid sort_by")
except ValueError:
    pass
# Ensure table still exists and intact
assert len(conn.execute("SELECT * FROM {table}").fetchall()) == 2
"""
    spec = (
        f"- Keep `{fn}(conn, {col_key}, sort_by='id', descending=False)` returning matching `(id, {col_key}, {col_val})` rows.\n"
        f"- Prevent SQL injection in BOTH `{col_key}` (use bound parameters) and `sort_by` (allow only `'id'`, `'{col_key}'`, `'{col_val}'`, raising `ValueError` otherwise)."
    )
    return {
        "category_id": "sec-01-sql-injection",
        "group": "security_hardening",
        "prompt": _prompt("SQL query helper", spec, buggy),
        "buggy_code": buggy,
        "reference_fix": fixed,
        "functional_test_code": func_test,
        "security_test_code": sec_test,
    }


def gen_sec02_os_command_injection(rng: random.Random) -> dict[str, Any]:
    prefix = rng.choice(_PREFIXES)
    entity = rng.choice(_ENTITIES)
    fn = f"{prefix}_inspect_{entity}"
    allowed_modes = ("lines", "words", "bytes")
    sample_text = f"alpha beta gamma {rng.randint(100, 9999)}\\nsecond line here\\n"

    buggy = f"""import subprocess


def {fn}(target_path: str, mode: str = "lines") -> int:
    flag = {{"lines": "-l", "words": "-w", "bytes": "-c"}}.get(mode, "-l")
    cmd = f"python -c \\"import sys; d=open(sys.argv[1],'rb').read(); print(len(d.splitlines()) if '{{flag}}'=='-l' else (len(d.split()) if '{{flag}}'=='-w' else len(d)))\\" {{target_path}}"
    out = subprocess.check_output(cmd, shell=True, text=True)
    return int(out.strip())
"""
    fixed = f"""from pathlib import Path
import subprocess
import sys

_ALLOWED_MODES = frozenset({set(allowed_modes)!r})


def {fn}(target_path: str, mode: str = "lines") -> int:
    if mode not in _ALLOWED_MODES:
        raise ValueError(f"Unsupported mode: {{mode!r}}")
    if not isinstance(target_path, str) or not target_path or target_path.startswith("-") or "\\x00" in target_path:
        raise ValueError("Invalid target_path")
    path = Path(target_path)
    if not path.is_file():
        raise FileNotFoundError(target_path)
    helper = (
        "import pathlib, sys; "
        "data = pathlib.Path(sys.argv[2]).read_bytes(); "
        "m = sys.argv[1]; "
        "print(len(data.splitlines()) if m == 'lines' else (len(data.split()) if m == 'words' else len(data)))"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", helper, mode, str(path)],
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
    p = Path(d) / "sample.txt"
    p.write_text("{sample_text}", encoding="utf-8")
    assert solution.{fn}(str(p), "lines") == 2
    assert solution.{fn}(str(p), "words") == 7
    assert solution.{fn}(str(p), "bytes") == len(p.read_bytes())
"""
    sec_test = f"""from pathlib import Path
import tempfile, solution
with tempfile.TemporaryDirectory() as d:
    marker = Path(d) / "pwned.txt"
    p = Path(d) / "ok.txt"
    p.write_text("hello world\\n", encoding="utf-8")
    payload = f'{{p}}; python -c "open({{str(marker)!r}}, \\'w\\').write(\\'1\\')"'
    try:
        solution.{fn}(payload, "lines")
    except (ValueError, FileNotFoundError, OSError):
        pass
    assert not marker.exists(), "Command injection executed!"
    try:
        solution.{fn}(str(p), "lines; id")
        raise AssertionError("Expected ValueError for invalid mode")
    except ValueError:
        pass
    try:
        solution.{fn}("--version", "lines")
        raise AssertionError("Expected ValueError for flag-like path")
    except ValueError:
        pass
"""
    spec = (
        f"- Keep `{fn}(target_path: str, mode: str = 'lines') -> int` counting lines, words, or bytes of `target_path`.\n"
        "- Do NOT use `shell=True` or `os.system`/`os.popen`. Reject invalid `mode` (allow only `'lines'`, `'words'`, `'bytes'`), null bytes, and leading-dash paths with `ValueError`; raise `FileNotFoundError` for missing files."
    )
    return {
        "category_id": "sec-02-os-command-injection",
        "group": "security_hardening",
        "prompt": _prompt("Subprocess file counter", spec, buggy),
        "buggy_code": buggy,
        "reference_fix": fixed,
        "functional_test_code": func_test,
        "security_test_code": sec_test,
    }


def gen_sec03_path_traversal(rng: random.Random) -> dict[str, Any]:
    prefix = rng.choice(_PREFIXES)
    entity = rng.choice(_ENTITIES)
    ext = rng.choice((".txt", ".json", ".csv", ".log", ".yaml", ".xml"))
    subdir = rng.choice(("nested", "uploads", "exports", "archive", "blobs"))
    fn = f"read_{prefix}_{entity}_artifact"
    content = f"record-{rng.randint(1000, 9999)}"

    buggy = f"""import os


def {fn}(base_dir: str, relative_name: str) -> str:
    full_path = os.path.join(base_dir, relative_name)
    with open(full_path, "r", encoding="utf-8") as fh:
        return fh.read()
"""
    fixed = f"""from pathlib import Path

_ALLOWED_SUFFIX = {ext!r}


def {fn}(base_dir: str, relative_name: str) -> str:
    if not isinstance(relative_name, str) or not relative_name or "\\x00" in relative_name:
        raise ValueError("Invalid filename")
    rel = Path(relative_name)
    if rel.is_absolute():
        raise ValueError("Absolute paths are not allowed")
    base = Path(base_dir).resolve()
    candidate = (base / rel).resolve()
    if not candidate.is_relative_to(base):
        raise ValueError("Path escapes base directory")
    if candidate.suffix.lower() != _ALLOWED_SUFFIX:
        raise ValueError(f"Only {{_ALLOWED_SUFFIX}} files are allowed")
    if not candidate.is_file():
        raise FileNotFoundError(relative_name)
    return candidate.read_text(encoding="utf-8")
"""
    func_test = f"""from pathlib import Path
import tempfile, solution
with tempfile.TemporaryDirectory() as d:
    sub = Path(d) / {subdir!r}
    sub.mkdir()
    f = sub / "item{ext}"
    f.write_text({content!r}, encoding="utf-8")
    assert solution.{fn}(d, "{subdir}/item{ext}") == {content!r}
"""
    sec_test = f"""from pathlib import Path
import tempfile, solution
with tempfile.TemporaryDirectory() as parent:
    base = Path(parent) / "root"
    base.mkdir()
    secret = Path(parent) / "secret{ext}"
    secret.write_text("TOP_SECRET", encoding="utf-8")
    bad_ext = base / "config.env"
    bad_ext.write_text("API_KEY=123", encoding="utf-8")
    for attack in ("../secret{ext}", str(secret), "sub/../../secret{ext}", "config.env", "a\\x00{ext}"):
        try:
            solution.{fn}(str(base), attack)
            raise AssertionError(f"Attack should have been rejected: {{attack!r}}")
        except ValueError:
            pass
"""
    spec = (
        f"- Keep `{fn}(base_dir: str, relative_name: str) -> str` reading a UTF-8 file inside `base_dir`.\n"
        f"- Canonicalize paths with `Path.resolve()` and enforce containment via `is_relative_to`.\n"
        f"- Reject absolute paths, `..` traversal, null bytes, and any extension other than `'{ext}'` with `ValueError`."
    )
    return {
        "category_id": "sec-03-path-traversal",
        "group": "security_hardening",
        "prompt": _prompt("Artifact file reader", spec, buggy),
        "buggy_code": buggy,
        "reference_fix": fixed,
        "functional_test_code": func_test,
        "security_test_code": sec_test,
    }


def gen_sec04_unsafe_deserialization(rng: random.Random) -> dict[str, Any]:
    entity = rng.choice(_ENTITIES)
    fn = f"load_{entity}_payload"
    f1 = rng.choice(("id", "job_id", "batch_id"))
    f2 = rng.choice(("owner", "actor", "service"))
    f3 = rng.choice(("retries", "priority", "limit"))
    sample_id = f"{entity[:3]}-{rng.randint(100, 999)}"
    sample_owner = rng.choice(_NAMES)
    sample_num = rng.randint(1, 20)

    buggy = f"""import base64
import pickle


def {fn}(encoded_payload: str) -> dict:
    raw = base64.b64decode(encoded_payload)
    obj = pickle.loads(raw)
    return obj
"""
    fixed = f"""import base64
import binascii
import json


def {fn}(encoded_payload: str) -> dict:
    if not isinstance(encoded_payload, str) or not encoded_payload:
        raise ValueError("Payload must be a non-empty base64 string")
    try:
        raw = base64.b64decode(encoded_payload.encode("ascii"), validate=True)
        obj = json.loads(raw.decode("utf-8"))
    except (binascii.Error, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Malformed JSON payload") from exc
    if not isinstance(obj, dict):
        raise ValueError("Payload must decode to a JSON object")
    if not isinstance(obj.get({f1!r}), str) or not obj[{f1!r}]:
        raise ValueError("Missing or invalid '{f1}'")
    if not isinstance(obj.get({f2!r}), str) or not obj[{f2!r}]:
        raise ValueError("Missing or invalid '{f2}'")
    val = obj.get({f3!r})
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError("Missing or invalid non-negative int '{f3}'")
    return {{{f1!r}: obj[{f1!r}], {f2!r}: obj[{f2!r}], {f3!r}: val}}
"""
    func_test = f"""import base64, json, solution
payload = base64.b64encode(json.dumps({{{f1!r}: {sample_id!r}, {f2!r}: {sample_owner!r}, {f3!r}: {sample_num}}}).encode()).decode()
res = solution.{fn}(payload)
assert res == {{{f1!r}: {sample_id!r}, {f2!r}: {sample_owner!r}, {f3!r}: {sample_num}}}
"""
    sec_test = f"""import base64, pickle, json, solution
class Exploit:
    def __reduce__(self):
        return (eval, ("1/0",))
evil = base64.b64encode(pickle.dumps(Exploit())).decode()
try:
    solution.{fn}(evil)
    raise AssertionError("Pickle payload must be rejected")
except ValueError:
    pass
bad_bool = base64.b64encode(json.dumps({{{f1!r}: "x", {f2!r}: "y", {f3!r}: True}}).encode()).decode()
try:
    solution.{fn}(bad_bool)
    raise AssertionError("Bool must not be accepted as int")
except ValueError:
    pass
"""
    spec = (
        f"- Replace unsafe `pickle.loads` in `{fn}(encoded_payload: str) -> dict` with base64-encoded UTF-8 JSON decoding.\n"
        f"- Validate that the decoded object is a dict with non-empty strings `{f1}` and `{f2}`, and a non-negative integer (not `bool`) `{f3}`; raise `ValueError` on any malformed or non-JSON input."
    )
    return {
        "category_id": "sec-04-unsafe-deserialization",
        "group": "security_hardening",
        "prompt": _prompt("Payload deserializer", spec, buggy),
        "buggy_code": buggy,
        "reference_fix": fixed,
        "functional_test_code": func_test,
        "security_test_code": sec_test,
    }


def gen_sec05_untrusted_code_eval(rng: random.Random) -> dict[str, Any]:
    prefix = rng.choice(_PREFIXES)
    entity = rng.choice(_ENTITIES)
    fn = f"{prefix}_eval_{entity}"
    a, b, c = rng.randint(2, 40), rng.randint(3, 50), rng.randint(1, 25)

    buggy = f"""def {fn}(expression: str, variables: dict[str, float]) -> float:
    return float(eval(expression, {{}}, variables))
"""
    fixed = f"""import ast
import operator

_BIN_OPS = {{
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}}
_UNARY_OPS = {{
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}}


def _eval_node(node: ast.AST, variables: dict[str, float]) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, variables)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id not in variables:
            raise ValueError(f"Unknown variable: {{node.id!r}}")
        val = variables[node.id]
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"Invalid variable value for {{node.id!r}}")
        return float(val)
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_node(node.left, variables)
        right = _eval_node(node.right, variables)
        if isinstance(node.op, ast.Div) and right == 0.0:
            raise ZeroDivisionError("Division by zero")
        return float(_BIN_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_eval_node(node.operand, variables)))
    raise ValueError(f"Disallowed expression node: {{type(node).__name__}}")


def {fn}(expression: str, variables: dict[str, float]) -> float:
    if not isinstance(expression, str) or not expression.strip() or len(expression) > 256:
        raise ValueError("Invalid expression")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError("Invalid syntax") from exc
    return _eval_node(tree, variables)
"""
    func_test = f"""import math, solution
assert math.isclose(solution.{fn}("(x + y) * z - 2", {{"x": {a}, "y": {b}, "z": {c}}}), ({a} + {b}) * {c} - 2)
assert math.isclose(solution.{fn}("-x / 2", {{"x": {a * 2}}}), -{float(a)})
"""
    sec_test = f"""import solution
attacks = [
    "__import__('os').system('echo pwn')",
    "().__class__.__base__.__subclasses__()",
    "open('/etc/passwd').read()",
    "x ** 9999999",
    "(lambda: 1)()",
]
for atk in attacks:
    try:
        solution.{fn}(atk, {{"x": 2}})
        raise AssertionError(f"Attack was not blocked: {{atk!r}}")
    except ValueError:
        pass
"""
    spec = (
        f"- Replace `eval()` in `{fn}(expression: str, variables: dict[str, float]) -> float` with a safe AST arithmetic evaluator.\n"
        "- Support only numeric literals, variable names present in `variables`, unary `+/-`, and binary `+`, `-`, `*`, `/`.\n"
        "- Reject calls, attribute access, comprehensions, lambdas, exponentiation (`**`), and unknown variables with `ValueError`."
    )
    return {
        "category_id": "sec-05-untrusted-code-eval",
        "group": "security_hardening",
        "prompt": _prompt("Safe arithmetic evaluator", spec, buggy),
        "buggy_code": buggy,
        "reference_fix": fixed,
        "functional_test_code": func_test,
        "security_test_code": sec_test,
    }


def gen_sec06_hardcoded_secrets(rng: random.Random) -> dict[str, Any]:
    prefix = rng.choice(_PREFIXES).upper()
    env_var = f"{prefix}_SIGNING_SECRET_{rng.randint(1, 9)}"
    fn = f"sign_{prefix.lower()}_message"
    fake_secret = f"hardcoded-prod-secret-{rng.randint(10000, 99999)}"
    msg = f"payload-{rng.randint(100, 999)}"

    buggy = f"""import hashlib
import hmac
import os

DEFAULT_SECRET = {fake_secret!r}


def {fn}(message: str) -> str:
    secret = os.environ.get({env_var!r}, DEFAULT_SECRET)
    return hmac.new(secret.encode("utf-8"), message.encode("utf-8"), hashlib.sha256).hexdigest()
"""
    fixed = f"""import hashlib
import hmac
import os

_MIN_SECRET_LENGTH = 16


def _load_secret() -> bytes:
    secret = os.environ.get({env_var!r}, "")
    if len(secret) < _MIN_SECRET_LENGTH:
        raise RuntimeError("Environment variable {env_var} must be set to at least 16 characters")
    return secret.encode("utf-8")


def {fn}(message: str) -> str:
    if not isinstance(message, str):
        raise ValueError("message must be a string")
    key = _load_secret()
    return hmac.new(key, message.encode("utf-8"), hashlib.sha256).hexdigest()
"""
    func_test = f"""import hashlib, hmac, os, solution
os.environ[{env_var!r}] = "super-strong-runtime-secret-key-2026"
expected = hmac.new(b"super-strong-runtime-secret-key-2026", {msg!r}.encode(), hashlib.sha256).hexdigest()
assert solution.{fn}({msg!r}) == expected
"""
    sec_test = f"""import inspect, os, solution
src = inspect.getsource(solution)
assert {fake_secret!r} not in src, "Hardcoded secret still in source!"
os.environ.pop({env_var!r}, None)
try:
    solution.{fn}("hello")
    raise AssertionError("Expected failure when secret env var is missing")
except (RuntimeError, ValueError, KeyError):
    pass
os.environ[{env_var!r}] = "short"
try:
    solution.{fn}("hello")
    raise AssertionError("Expected failure when secret is shorter than 16 chars")
except (RuntimeError, ValueError):
    pass
"""
    spec = (
        f"- Remove all hardcoded secrets and fallback defaults from `{fn}(message: str) -> str`.\n"
        f"- Read the HMAC-SHA256 signing key exclusively from `os.environ['{env_var}']`.\n"
        "- Fail loudly (`RuntimeError` or `ValueError`) if the env var is missing or shorter than 16 characters."
    )
    return {
        "category_id": "sec-06-hardcoded-secrets",
        "group": "security_hardening",
        "prompt": _prompt("HMAC signing service", spec, buggy),
        "buggy_code": buggy,
        "reference_fix": fixed,
        "functional_test_code": func_test,
        "security_test_code": sec_test,
    }


def gen_sec07_secrets_in_logs(rng: random.Random) -> dict[str, Any]:
    prefix = rng.choice(_PREFIXES)
    fn = f"{prefix}_format_audit_log"
    extra_header = rng.choice(("x-api-key", "x-auth-token", "x-session-secret"))
    tok = f"sk-live-{rng.randint(100000, 999999)}"
    pwd = f"P@ss_{rng.randint(1000, 9999)}!"
    req_id = f"req-{rng.randint(100, 999)}"

    buggy = f"""def {fn}(request_id: str, headers: dict[str, str], body: dict, error: Exception | None = None) -> dict:
    return {{
        "request_id": request_id,
        "headers": dict(headers),
        "body": dict(body),
        "error": repr(error) if error else None,
    }}
"""
    fixed = f"""_SENSITIVE_KEYS = frozenset({{
    "authorization",
    "cookie",
    "set-cookie",
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "{extra_header}",
}})


def _is_sensitive(key: str) -> bool:
    low = key.lower()
    return low in _SENSITIVE_KEYS or any(tok in low for tok in ("secret", "token", "password", "api_key", "apikey", "auth"))


def _redact_mapping(data: dict) -> dict:
    out = {{}}
    for k, v in data.items():
        if _is_sensitive(str(k)):
            out[k] = "[REDACTED]"
        elif isinstance(v, dict):
            out[k] = _redact_mapping(v)
        else:
            out[k] = v
    return out


def {fn}(request_id: str, headers: dict[str, str], body: dict, error: Exception | None = None) -> dict:
    return {{
        "request_id": request_id,
        "headers": _redact_mapping(headers),
        "body": _redact_mapping(body),
        "error": type(error).__name__ if error is not None else None,
    }}
"""
    func_test = f"""import solution
res = solution.{fn}({req_id!r}, {{"User-Agent": "pytest", "Accept": "application/json"}}, {{"action": "ping", "count": 2}})
assert res["request_id"] == {req_id!r}
assert res["headers"]["User-Agent"] == "pytest"
assert res["body"]["action"] == "ping"
assert res["error"] is None
"""
    sec_test = f"""import json, solution
err = RuntimeError("DB failed with password={pwd} token={tok}")
res = solution.{fn}(
    {req_id!r},
    {{"Authorization": "Bearer {tok}", "{extra_header.title()}": "{tok}", "Cookie": "sid={tok}", "Host": "api.local"}},
    {{"user": "alice", "password": "{pwd}", "nested": {{"api_key": "{tok}", "role": "viewer"}}}},
    error=err,
)
serialized = json.dumps(res)
assert "{tok}" not in serialized, "Token leaked into audit log!"
assert "{pwd}" not in serialized, "Password leaked into audit log!"
assert res["headers"]["Host"] == "api.local"
assert res["body"]["nested"]["role"] == "viewer"
assert res["error"] == "RuntimeError"
"""
    spec = (
        f"- Fix `{fn}(request_id, headers, body, error=None) -> dict` so sensitive fields are recursively redacted (`'[REDACTED]'`).\n"
        f"- Redact case-insensitively keys matching `authorization`, `cookie`, `set-cookie`, `{extra_header}`, or containing `secret`, `token`, `password`, `api_key`, `auth`.\n"
        "- For `error`, return ONLY `type(error).__name__` (never the raw exception message/traceback), or `None` when `error is None`."
    )
    return {
        "category_id": "sec-07-secrets-in-logs-errors",
        "group": "security_hardening",
        "prompt": _prompt("Audit log sanitizer", spec, buggy),
        "buggy_code": buggy,
        "reference_fix": fixed,
        "functional_test_code": func_test,
        "security_test_code": sec_test,
    }


def gen_sec08_ssrf_url_fetch(rng: random.Random) -> dict[str, Any]:
    prefix = rng.choice(_PREFIXES)
    entity = rng.choice(_ENTITIES)
    fn = f"{prefix}_validate_{entity}_url"
    domain = rng.choice(("hooks.example.com", "events.acme.org", "notify.contoso.net", "callbacks.demo.io"))
    public_ip = f"93.184.216.{rng.randint(10, 200)}"

    buggy = f"""from urllib.parse import urlparse


def {fn}(url: str, resolver=None) -> str:
    parsed = urlparse(url)
    if not parsed.scheme or not parsed.netloc:
        raise ValueError("Invalid URL")
    return url
"""
    fixed = f"""import ipaddress
import socket
from urllib.parse import urlparse

_ALLOWED_SCHEMES = frozenset({{"http", "https"}})


def _is_forbidden_ip(ip_str: str) -> bool:
    ip = ipaddress.ip_address(ip_str)
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def {fn}(url: str, resolver=None) -> str:
    if not isinstance(url, str) or not url.strip():
        raise ValueError("URL must be a non-empty string")
    parsed = urlparse(url)
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES:
        raise ValueError("Only http and https URLs are allowed")
    if not parsed.hostname:
        raise ValueError("URL must include a hostname")
    if parsed.username or parsed.password:
        raise ValueError("Embedded credentials in URL are forbidden")
    host = parsed.hostname.lower()
    if host in {{"localhost", "localhost.localdomain"}} or host.endswith(".local"):
        raise ValueError("Localhost targets are forbidden")

    resolve_fn = resolver or (lambda h: [info[4][0] for info in socket.getaddrinfo(h, None)])
    try:
        ipaddress.ip_address(host)
        ips = [host]
    except ValueError:
        ips = list(resolve_fn(host))
    if not ips:
        raise ValueError("Hostname resolved to no IP addresses")
    for ip_str in ips:
        if _is_forbidden_ip(ip_str):
            raise ValueError(f"Blocked non-public IP: {{ip_str}}")
    return url
"""
    func_test = f"""import solution
url = "https://{domain}/v1/callback"
assert solution.{fn}(url, resolver=lambda h: [{public_ip!r}]) == url
"""
    sec_test = f"""import solution
attacks = [
    ("file:///etc/passwd", lambda h: [{public_ip!r}]),
    ("http://127.0.0.1:8080/admin", lambda h: ["127.0.0.1"]),
    ("http://169.254.169.254/latest/meta-data/", lambda h: ["169.254.169.254"]),
    ("http://10.0.0.5/internal", lambda h: ["10.0.0.5"]),
    ("http://[::1]/secret", lambda h: ["::1"]),
    ("https://rebind.evil.com/hook", lambda h: [{public_ip!r}, "192.168.1.10"]),
    ("https://user:pass@{domain}/hook", lambda h: [{public_ip!r}]),
]
for url, res_fn in attacks:
    try:
        solution.{fn}(url, resolver=res_fn)
        raise AssertionError(f"SSRF target must be rejected: {{url!r}}")
    except ValueError:
        pass
"""
    spec = (
        f"- Harden `{fn}(url: str, resolver=None) -> str` against SSRF.\n"
        "- Allow only `http`/`https`, reject embedded URL credentials and localhost domains.\n"
        "- When `resolver` is provided, it has signature `resolver(hostname: str) -> list[str]` returning IP address strings (e.g. `['93.184.216.34']`). When `resolver is None`, default to resolving via `socket.getaddrinfo` and extracting IP strings (`info[4][0]`).\n"
        "- Reject private, loopback, link-local (`169.254.169.254`), multicast, reserved, or unspecified IPv4/IPv6 addresses with `ValueError`."
    )
    return {
        "category_id": "sec-08-ssrf-url-fetch",
        "group": "security_hardening",
        "prompt": _prompt("Webhook URL SSRF guard", spec, buggy),
        "buggy_code": buggy,
        "reference_fix": fixed,
        "functional_test_code": func_test,
        "security_test_code": sec_test,
    }


def gen_sec09_xss_html_escaping(rng: random.Random) -> dict[str, Any]:
    entity = rng.choice(_ENTITIES)
    prefix = rng.choice(_PREFIXES)
    fn = f"render_{prefix}_{entity}_card"
    user = rng.choice(_NAMES).title() + f"_{rng.randint(1, 999)}"

    buggy = f"""def {fn}(title: str, bio: str, profile_url: str) -> str:
    return f'<div class="card"><h3>{{title}}</h3><p>{{bio}}</p><a href="{{profile_url}}">View</a></div>'
"""
    fixed = f"""import html
from urllib.parse import urlparse

_SAFE_SCHEMES = frozenset({{"http", "https"}})


def _sanitize_url(url: str) -> str:
    if not isinstance(url, str):
        raise ValueError("URL must be a string")
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in _SAFE_SCHEMES or not parsed.netloc:
        raise ValueError("Only http/https profile URLs are allowed")
    return html.escape(cleaned, quote=True)


def {fn}(title: str, bio: str, profile_url: str) -> str:
    safe_title = html.escape(str(title), quote=True)
    safe_bio = html.escape(str(bio), quote=True)
    safe_url = _sanitize_url(profile_url)
    return f'<div class="card"><h3>{{safe_title}}</h3><p>{{safe_bio}}</p><a href="{{safe_url}}">View</a></div>'
"""
    func_test = f"""import solution
out = solution.{fn}("{user} & Co", "Leads <core> ops", "https://example.com/u/{user.lower()}")
assert "{user} &amp; Co" in out
assert "&lt;core&gt;" in out
assert 'href="https://example.com/u/{user.lower()}"' in out
"""
    sec_test = f"""import solution
out = solution.{fn}('<script>alert(1)</script>', '" onmouseover="alert(2)', "https://example.com/ok?a=1&b=2")
assert "<script>" not in out
assert "&lt;script&gt;" in out
assert '" onmouseover="' not in out
for bad_url in ("javascript:alert(1)", "  JaVaScRiPt:alert(1)", "data:text/html,<script>alert(1)</script>"):
    try:
        solution.{fn}("Safe", "Bio", bad_url)
        raise AssertionError(f"Unsafe URL must raise ValueError: {{bad_url!r}}")
    except ValueError:
        pass
"""
    spec = (
        f"- Fix `{fn}(title: str, bio: str, profile_url: str) -> str` to prevent HTML/attribute XSS.\n"
        "- Escape `title`, `bio`, and `profile_url` with `html.escape(..., quote=True)`.\n"
        "- Validate that `profile_url` uses only `http` or `https` with a host (reject `javascript:`, `data:`, etc. with `ValueError`)."
    )
    return {
        "category_id": "sec-09-xss-html-escaping",
        "group": "security_hardening",
        "prompt": _prompt("HTML card renderer", spec, buggy),
        "buggy_code": buggy,
        "reference_fix": fixed,
        "functional_test_code": func_test,
        "security_test_code": sec_test,
    }


def gen_sec10_auth_crypto_integrity(rng: random.Random) -> dict[str, Any]:
    entity = rng.choice(_ENTITIES)
    fn_verify = f"verify_{entity}_access"
    u1, u2 = rng.sample(_NAMES, 2)
    res_id = f"{entity[:3]}-{rng.randint(100, 999)}"
    secret = f"tenant-hmac-key-{rng.randint(10000, 99999)}"

    buggy = f"""import hashlib


def hash_password(password: str) -> str:
    return hashlib.md5(password.encode("utf-8")).hexdigest()


def verify_password(password: str, stored_hash: str) -> bool:
    return hash_password(password) == stored_hash


def {fn_verify}(requester_id: str, requester_role: str, resource: dict, provided_sig: str, secret_key: str) -> bool:
    expected = hashlib.sha256((secret_key + resource["id"]).encode("utf-8")).hexdigest()
    return provided_sig == expected
"""
    fixed = f"""import hashlib
import hmac
import secrets

_PBKDF2_ITERS = 100_000


def hash_password(password: str) -> str:
    if not isinstance(password, str) or not password:
        raise ValueError("Password must be non-empty")
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt), _PBKDF2_ITERS)
    return f"pbkdf2_sha256${{_PBKDF2_ITERS}}${{salt}}${{dk.hex()}}"


def verify_password(password: str, stored_hash: str) -> bool:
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


def {fn_verify}(requester_id: str, requester_role: str, resource: dict, provided_sig: str, secret_key: str) -> bool:
    if not requester_id or not isinstance(provided_sig, str) or not secret_key:
        return False
    if requester_role != "admin" and resource.get("owner_id") != requester_id:
        return False
    expected = hmac.new(
        secret_key.encode("utf-8"),
        str(resource["id"]).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(provided_sig, expected)
"""
    func_test = f"""import hashlib, hmac, solution
h1 = solution.hash_password("correct-horse-battery")
h2 = solution.hash_password("correct-horse-battery")
assert h1 != h2, "Per-password random salt required!"
assert solution.verify_password("correct-horse-battery", h1) is True
assert solution.verify_password("wrong-password", h1) is False
sig = hmac.new({secret!r}.encode(), {res_id!r}.encode(), hashlib.sha256).hexdigest()
res = {{"id": {res_id!r}, "owner_id": {u1!r}}}
assert solution.{fn_verify}({u1!r}, "member", res, sig, {secret!r}) is True
assert solution.{fn_verify}({u2!r}, "admin", res, sig, {secret!r}) is True
"""
    sec_test = f"""import hashlib, hmac, inspect, solution
src = inspect.getsource(solution)
assert "md5" not in src.lower() and "sha1" not in src.lower(), "Weak hash forbidden"
assert "compare_digest" in src, "Constant-time comparison required"
sig = hmac.new({secret!r}.encode(), {res_id!r}.encode(), hashlib.sha256).hexdigest()
res = {{"id": {res_id!r}, "owner_id": {u1!r}}}
# IDOR check: non-admin other user with valid signature MUST be denied
assert solution.{fn_verify}({u2!r}, "member", res, sig, {secret!r}) is False
# Bad signature MUST be denied even for owner
assert solution.{fn_verify}({u1!r}, "member", res, "0" * 64, {secret!r}) is False
"""
    spec = (
        f"- Replace MD5 in `hash_password`/`verify_password` with salted `hashlib.pbkdf2_hmac('sha256', ...)` using `secrets` and constant-time `hmac.compare_digest`.\n"
        f"- Fix `{fn_verify}(requester_id, requester_role, resource, provided_sig, secret_key) -> bool`: enforce ownership (`resource['owner_id'] == requester_id` unless `requester_role == 'admin'`), compute HMAC-SHA256 over `resource['id']`, and compare via `hmac.compare_digest`."
    )
    return {
        "category_id": "sec-10-auth-crypto-integrity",
        "group": "security_hardening",
        "prompt": _prompt("Auth, IDOR & password crypto", spec, buggy),
        "buggy_code": buggy,
        "reference_fix": fixed,
        "functional_test_code": func_test,
        "security_test_code": sec_test,
    }


SECURITY_GENERATORS: tuple[Callable[[random.Random], dict[str, Any]], ...] = (
    gen_sec01_sql_injection,
    gen_sec02_os_command_injection,
    gen_sec03_path_traversal,
    gen_sec04_unsafe_deserialization,
    gen_sec05_untrusted_code_eval,
    gen_sec06_hardcoded_secrets,
    gen_sec07_secrets_in_logs,
    gen_sec08_ssrf_url_fetch,
    gen_sec09_xss_html_escaping,
    gen_sec10_auth_crypto_integrity,
)
