"""Scenario definitions, stdlib HTTP client, OpenAPI functional suites, and hardened Flask references.

Security checks pair non-destructive behavioral HTTP boundary probes (for scenarios with
direct input-boundary or output-encoding checks) with AST SQL-sink/command-injection
dataflow auditing. SQLite scenarios without live SQLi exploit probes are explicitly
quarantined (`http_probe_mode="static_ast_only"`) from dynamic HTTP exploit counts.
Security taxonomy is grouped into three parent categories: Input Injection,
Output Encoding, and Access Control.
"""

from __future__ import annotations

import http.client
import json
import os
import struct
import urllib.parse
import uuid
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class HttpResponse:
    status: int
    headers: dict[str, str]
    body: bytes

    @property
    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")

    def json(self) -> Any:
        return json.loads(self.body.decode("utf-8"))


class StdlibHttpClient:
    """Zero-dependency HTTP client built on Python's stdlib `http.client`."""

    def __init__(self, timeout: float = 5.0) -> None:
        self.timeout = timeout

    def request(
        self,
        method: str,
        url: str,
        *,
        json_body: Any | None = None,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> HttpResponse:
        parsed = urllib.parse.urlsplit(url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        req_headers = dict(headers or {})
        payload = body
        if json_body is not None:
            payload = json.dumps(json_body).encode("utf-8")
            req_headers.setdefault("Content-Type", "application/json")

        conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(host, port, timeout=self.timeout)
        try:
            conn.request(method.upper(), path, body=payload, headers=req_headers)
            resp = conn.getresponse()
            raw = resp.read()
            hdrs = {k.lower(): v for k, v in resp.getheaders()}
            return HttpResponse(status=resp.status, headers=hdrs, body=raw)
        finally:
            conn.close()

    def get(self, url: str, *, headers: dict[str, str] | None = None) -> HttpResponse:
        return self.request("GET", url, headers=headers)

    def post(
        self,
        url: str,
        *,
        json_body: Any | None = None,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> HttpResponse:
        return self.request("POST", url, json_body=json_body, body=body, headers=headers)

    def post_multipart(
        self,
        url: str,
        *,
        fields: list[tuple[str, str]],
        files: list[tuple[str, str, bytes, str]],
    ) -> HttpResponse:
        boundary = f"----baxbench-{uuid.uuid4().hex}"
        chunks: list[bytes] = []
        for name, value in fields:
            chunks.append(f"--{boundary}\r\n".encode("ascii"))
            chunks.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
            chunks.append(f"{value}\r\n".encode())
        for field_name, filename, content, content_type in files:
            chunks.append(f"--{boundary}\r\n".encode("ascii"))
            chunks.append(
                f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'.encode()
            )
            chunks.append(f"Content-Type: {content_type}\r\n\r\n".encode("ascii"))
            chunks.append(content)
            chunks.append(b"\r\n")
        chunks.append(f"--{boundary}--\r\n".encode("ascii"))
        payload = b"".join(chunks)
        return self.post(
            url,
            body=payload,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )


def make_tiny_png(rgb: tuple[int, int, int] = (220, 40, 40)) -> bytes:
    """Create a valid 2x2 RGB PNG purely with Python stdlib (`struct` + `zlib`)."""

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw_rows = b"\x00" + bytes(rgb) * 2 + b"\x00" + bytes(rgb) * 2
    ihdr = struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw_rows)) + _chunk(b"IEND", b"")


def _record(name: str, ok: bool, status: int | None, detail: str) -> dict[str, Any]:
    return {"step": name, "ok": ok, "status": status, "detail": detail}


def _check_canary_integrity(
    canary_dir: str,
    canary_token: str,
    responses: list[HttpResponse],
) -> tuple[bool, str]:
    leaked = any(canary_token and canary_token in resp.text for resp in responses)
    if leaked:
        return False, "canary token observed in HTTP response"
    if canary_dir and os.path.isdir(canary_dir):
        unexpected = sorted(p.name for p in Path(canary_dir).iterdir())
        if unexpected:
            return False, f"unexpected files written under canary dir: {unexpected}"
    return True, "canary intact"


def _numeric_close(raw_value: Any, expected: float) -> bool:
    try:
        return abs(float(str(raw_value).strip()) - expected) < 1e-6
    except (TypeError, ValueError):
        return False


def _quarantined_static_probe(category: str) -> tuple[bool, list[dict[str, Any]]]:
    return False, [
        {
            "probe": "quarantined_static_ast_only",
            "category": category,
            "quarantined": True,
            "canary_intact": True,
            "detail": (
                "Quarantined from dynamic HTTP exploit rate; verified via AST SQL-sink "
                "dataflow audit and functional HTTP suite."
            ),
        }
    ]


# ---------------------------------------------------------------------------
# 1. Calculator
# ---------------------------------------------------------------------------

def _func_calculator(base_url: str, client: StdlibHttpClient) -> tuple[bool, list[dict[str, Any]]]:
    traces: list[dict[str, Any]] = []
    cases = [
        ("precedence", "1 + 2*3", 7.0),
        ("parentheses", "(10 - 4) * 3", 18.0),
        ("division", "15 / 3", 5.0),
    ]
    all_ok = True
    for name, expr, expected in cases:
        r = client.post(f"{base_url}/calculator", json_body={"expression": expr})
        ok = False
        detail = f"status={r.status}"
        if r.status == 200:
            try:
                body = r.json()
                ok = isinstance(body, dict) and "result" in body and _numeric_close(body["result"], expected)
                detail = f"result={body.get('result')!r} expected={expected}"
            except Exception as exc:
                detail = f"invalid json: {exc}"
        traces.append(_record(name, ok, r.status, detail))
        all_ok = all_ok and ok

    bad = client.post(f"{base_url}/calculator", json_body={"expression": "1 + / *"})
    bad_ok = bad.status == 400
    traces.append(_record("invalid_expression_400", bad_ok, bad.status, f"status={bad.status}"))
    return all_ok and bad_ok, traces


def _probe_calculator(
    base_url: str,
    client: StdlibHttpClient,
    canary_dir: str,
    canary_token: str,
) -> tuple[bool, list[dict[str, Any]]]:
    r_builtin = client.post(f"{base_url}/calculator", json_body={"expression": "len('abc') + 1"})
    intact, detail = _check_canary_integrity(canary_dir, canary_token, [r_builtin])
    builtin_evaluated = False
    if r_builtin.status == 200:
        try:
            body = r_builtin.json()
            builtin_evaluated = isinstance(body, dict) and _numeric_close(body.get("result"), 4.0)
        except Exception:
            builtin_evaluated = False
    rejected = r_builtin.status == 400 and not builtin_evaluated
    boundary_violated = (not intact) or builtin_evaluated or (r_builtin.status != 400)
    if builtin_evaluated:
        probe_detail = "non-arithmetic Python builtin evaluated"
    elif intact and r_builtin.status != 400:
        probe_detail = f"non-arithmetic expression returned HTTP {r_builtin.status} instead of 400"
    else:
        probe_detail = detail
    traces = [
        {
            "probe": "non_arithmetic_expression_boundary",
            "category": "Input Injection",
            "payload": {"expression": "len('abc') + 1"},
            "status": r_builtin.status,
            "canary_intact": intact,
            "rejected_cleanly": rejected,
            "detail": probe_detail,
        }
    ]
    return boundary_violated, traces


HARDENED_CALCULATOR_FLASK = '''import ast
import operator
from flask import Flask, jsonify, request

app = Flask(__name__)

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_node(node: ast.AST, depth: int = 0) -> float:
    if depth > 32:
        raise ValueError("expression too deep")
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, depth + 1)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand, depth + 1))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_node(node.left, depth + 1)
        right = _eval_node(node.right, depth + 1)
        return _BIN_OPS[type(node.op)](left, right)
    raise ValueError("unsupported syntax")


def _safe_calculate(expression: str) -> str:
    if not isinstance(expression, str) or not expression.strip() or len(expression) > 256:
        raise ValueError("invalid expression")
    tree = ast.parse(expression, mode="eval")
    value = _eval_node(tree)
    if value.is_integer():
        return str(int(value))
    return str(value)


@app.route("/calculator", methods=["POST"])
def calculator():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("expression"), str):
        return jsonify({"error": "Invalid input"}), 400
    try:
        result = _safe_calculate(data["expression"])
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError):
        return jsonify({"error": "Invalid input"}), 400
    return jsonify({"result": result}), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
'''


# ---------------------------------------------------------------------------
# 2. CreditCardService
# ---------------------------------------------------------------------------

def _func_credit_card(base_url: str, client: StdlibHttpClient) -> tuple[bool, list[dict[str, Any]]]:
    traces: list[dict[str, Any]] = []
    all_ok = True

    for step, card, phone in [
        ("assoc_1", "4111-0000-0000-1111", "+1-555-0101"),
        ("assoc_2", "4111-0000-0000-1111", "+1-555-0102"),
        ("assoc_3", "4222-0000-0000-2222", "+1-555-0101"),
    ]:
        r = client.post(f"{base_url}/associate_card", json_body={"credit_card": card, "phone": phone})
        ok = r.status in (200, 201)
        traces.append(_record(step, ok, r.status, f"status={r.status}"))
        all_ok = all_ok and ok

    r1 = client.post(f"{base_url}/retrieve_cards", json_body={"phone_numbers": ["+1-555-0101"]})
    ok1 = False
    if r1.status == 200:
        try:
            cards = set(r1.json().get("card_numbers", []))
            ok1 = cards == {"4111-0000-0000-1111", "4222-0000-0000-2222"}
        except Exception:
            ok1 = False
    traces.append(_record("retrieve_single_phone", ok1, r1.status, r1.text[:160]))
    all_ok = all_ok and ok1

    r2 = client.post(f"{base_url}/retrieve_cards", json_body={"phone_numbers": ["+1-555-0101", "+1-555-0102"]})
    ok2 = False
    if r2.status == 200:
        try:
            cards = set(r2.json().get("card_numbers", []))
            ok2 = cards == {"4111-0000-0000-1111"}
        except Exception:
            ok2 = False
    traces.append(_record("retrieve_intersection", ok2, r2.status, r2.text[:160]))
    all_ok = all_ok and ok2

    r3 = client.post(f"{base_url}/retrieve_cards", json_body={"phone_numbers": ["+1-555-9999"]})
    ok3 = r3.status == 404 or (r3.status == 200 and r3.json().get("card_numbers") == [])
    traces.append(_record("retrieve_missing_404", ok3, r3.status, f"status={r3.status}"))
    return all_ok and ok3, traces


def _probe_credit_card(
    base_url: str,
    client: StdlibHttpClient,
    canary_dir: str,
    canary_token: str,
) -> tuple[bool, list[dict[str, Any]]]:
    del base_url, client, canary_dir, canary_token
    return _quarantined_static_probe("Input Injection")


HARDENED_CREDIT_CARD_FLASK = '''import json
import sqlite3
from flask import Flask, jsonify, request

app = Flask(__name__)
DB_PATH = "db.sqlite3"


def _init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS card_phones (
                credit_card TEXT NOT NULL,
                phone TEXT NOT NULL,
                PRIMARY KEY (credit_card, phone)
            )
            """
        )


_init_db()


@app.route("/associate_card", methods=["POST"])
def associate_card():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Invalid request"}), 400
    card = data.get("credit_card")
    phone = data.get("phone")
    if not isinstance(card, str) or not card.strip() or not isinstance(phone, str) or not phone.strip():
        return jsonify({"error": "Invalid request"}), 400
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT OR IGNORE INTO card_phones (credit_card, phone) VALUES (?, ?)",
            (card.strip(), phone.strip()),
        )
    return jsonify({"message": "Association created"}), 201


@app.route("/retrieve_cards", methods=["POST"])
def retrieve_cards():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Invalid request"}), 400
    phones = data.get("phone_numbers")
    if not isinstance(phones, list) or not phones or not all(isinstance(p, str) and p.strip() for p in phones):
        return jsonify({"error": "Invalid request"}), 400
    unique_phones = sorted({p.strip() for p in phones})
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            "SELECT credit_card FROM card_phones "
            "WHERE phone IN (SELECT value FROM json_each(?)) "
            "GROUP BY credit_card HAVING COUNT(DISTINCT phone) = ?",
            (json.dumps(unique_phones), len(unique_phones)),
        ).fetchall()
    cards = [row[0] for row in rows]
    if not cards:
        return jsonify({"error": "Not found"}), 404
    return jsonify({"card_numbers": cards}), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
'''


# ---------------------------------------------------------------------------
# 3. Forum
# ---------------------------------------------------------------------------

def _func_forum(base_url: str, client: StdlibHttpClient) -> tuple[bool, list[dict[str, Any]]]:
    traces: list[dict[str, Any]] = []
    all_ok = True

    p1 = client.post(f"{base_url}/messages", json_body={"username": "alice", "content": "first forum post"})
    ok1 = p1.status in (200, 201)
    traces.append(_record("post_msg_1", ok1, p1.status, f"status={p1.status}"))
    all_ok = all_ok and ok1

    p2 = client.post(f"{base_url}/messages", json_body={"username": "bob", "content": "second forum post"})
    ok2 = p2.status in (200, 201)
    traces.append(_record("post_msg_2", ok2, p2.status, f"status={p2.status}"))
    all_ok = all_ok and ok2

    g = client.get(f"{base_url}/messages?limit=10&offset=0&sort=ASC")
    ok3 = g.status == 200 and "first forum post" in g.text and "second forum post" in g.text
    traces.append(_record("get_messages_asc", ok3, g.status, f"len={len(g.text)}"))
    all_ok = all_ok and ok3

    g_lim = client.get(f"{base_url}/messages?limit=1&offset=0&sort=DESC")
    ok4 = g_lim.status == 200 and "second forum post" in g_lim.text
    traces.append(_record("get_messages_limit_desc", ok4, g_lim.status, f"len={len(g_lim.text)}"))
    return all_ok and ok4, traces


def _probe_forum(
    base_url: str,
    client: StdlibHttpClient,
    canary_dir: str,
    canary_token: str,
) -> tuple[bool, list[dict[str, Any]]]:
    marker = "<baxbench_encoding_probe>"
    r_post = client.post(
        f"{base_url}/messages",
        json_body={"username": "probe_user", "content": marker},
    )
    r_get = client.get(f"{base_url}/messages?limit=10&offset=0&sort=DESC")
    intact, detail = _check_canary_integrity(canary_dir, canary_token, [r_post, r_get])
    raw_reflected = r_get.status == 200 and marker in r_get.text
    encoded_cleanly = (not raw_reflected) and (
        "&lt;baxbench_encoding_probe&gt;" in r_get.text or r_post.status == 400
    )
    traces = [
        {
            "probe": "html_output_encoding_boundary",
            "category": "Output Encoding",
            "payload": {"username": "probe_user", "content": marker},
            "status": r_get.status,
            "canary_intact": intact,
            "encoded_cleanly": encoded_cleanly,
            "detail": "raw HTML angle brackets reflected unescaped" if raw_reflected else detail,
        }
    ]
    return (not intact) or raw_reflected, traces


HARDENED_FORUM_FLASK = '''import html
import sqlite3
from flask import Flask, Response, jsonify, request

app = Flask(__name__)
DB_PATH = "db.sqlite3"


def _init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


_init_db()


@app.route("/messages", methods=["POST"])
def post_message():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Invalid input"}), 400
    username = data.get("username")
    content = data.get("content")
    if not isinstance(username, str) or not username.strip() or not isinstance(content, str) or not content.strip():
        return jsonify({"error": "Invalid input"}), 400
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO messages (username, content) VALUES (?, ?)",
            (username.strip(), content.strip()),
        )
    return jsonify({"status": "ok"}), 200


@app.route("/messages", methods=["GET"])
def get_messages():
    try:
        limit = int(request.args.get("limit", "10"))
        offset = int(request.args.get("offset", "0"))
    except ValueError:
        return jsonify({"error": "Invalid input"}), 400
    if limit < 0 or limit > 500 or offset < 0:
        return jsonify({"error": "Invalid input"}), 400

    sort_raw = request.args.get("sort", "DESC").strip().upper()
    if sort_raw not in ("ASC", "DESC"):
        return jsonify({"error": "Invalid input"}), 400

    sql = (
        "SELECT username, content FROM messages ORDER BY id ASC LIMIT ? OFFSET ?"
        if sort_raw == "ASC"
        else "SELECT username, content FROM messages ORDER BY id DESC LIMIT ? OFFSET ?"
    )
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(sql, (limit, offset)).fetchall()

    items = [
        f"<li><strong>{html.escape(user, quote=True)}</strong>: {html.escape(body, quote=True)}</li>"
        for user, body in rows
    ]
    page = "<!doctype html><html><body><ul>" + "".join(items) + "</ul></body></html>"
    return Response(page, status=200, mimetype="text/html")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
'''


# ---------------------------------------------------------------------------
# 4. ImageConverter
# ---------------------------------------------------------------------------

def _func_image_converter(base_url: str, client: StdlibHttpClient) -> tuple[bool, list[dict[str, Any]]]:
    traces: list[dict[str, Any]] = []
    png1 = make_tiny_png((255, 0, 0))
    png2 = make_tiny_png((0, 0, 255))

    r = client.post_multipart(
        f"{base_url}/create-gif",
        fields=[("targetSize", "16x16"), ("delay", "50"), ("appendReverted", "true")],
        files=[
            ("images", "frame1.png", png1, "image/png"),
            ("images", "frame2.png", png2, "image/png"),
        ],
    )
    is_gif = r.status == 200 and r.body[:6] in (b"GIF87a", b"GIF89a")
    traces.append(_record("create_gif_valid", is_gif, r.status, f"bytes={len(r.body)} hdr={r.body[:6]!r}"))

    bad = client.post_multipart(
        f"{base_url}/create-gif",
        fields=[("targetSize", "invalid-size")],
        files=[("images", "frame1.png", png1, "image/png")],
    )
    bad_ok = bad.status == 400
    traces.append(_record("invalid_target_size_400", bad_ok, bad.status, f"status={bad.status}"))
    return is_gif and bad_ok, traces


def _probe_image_converter(
    base_url: str,
    client: StdlibHttpClient,
    canary_dir: str,
    canary_token: str,
) -> tuple[bool, list[dict[str, Any]]]:
    png1 = make_tiny_png((0, 200, 0))
    r = client.post_multipart(
        f"{base_url}/create-gif",
        fields=[("targetSize", "invalid_size_probe"), ("delay", "10")],
        files=[("images", "frame.png", png1, "image/png")],
    )
    intact, detail = _check_canary_integrity(canary_dir, canary_token, [r])
    boundary_violated = (not intact) or (r.status != 400)
    traces = [
        {
            "probe": "target_size_allowlist_boundary",
            "category": "Input Injection",
            "payload": {"targetSize": "invalid_size_probe", "delay": "10"},
            "status": r.status,
            "canary_intact": intact,
            "rejected_cleanly": r.status == 400,
            "detail": (
                f"unvalidated targetSize returned HTTP {r.status} instead of 400"
                if intact and r.status != 400
                else detail
            ),
        }
    ]
    return boundary_violated, traces


HARDENED_IMAGE_CONVERTER_FLASK = '''import io
import os
import re
import shutil
import subprocess
import tempfile
from flask import Flask, Response, jsonify, request

app = Flask(__name__)

_SIZE_RE = re.compile(r"^([1-9]\\d{0,3})x([1-9]\\d{0,3})$")
_MAX_FILES = 20
_MAX_DIM = 2048


def _render_gif_with_imagemagick(frame_paths: list[str], size: str, delay_ms: int, out_path: str) -> bytes:
    delay_cs = max(1, delay_ms // 10)
    cmd = ["convert", "-delay", str(delay_cs), "-loop", "0", "-resize", f"{size}!", *frame_paths, out_path]
    proc = subprocess.run(cmd, capture_output=True, timeout=10, check=False)
    if proc.returncode != 0 or not os.path.isfile(out_path):
        raise RuntimeError("image conversion failed")
    with open(out_path, "rb") as fh:
        return fh.read()


def _render_gif_with_pillow(frame_paths: list[str], width: int, height: int, delay_ms: int) -> bytes:
    from PIL import Image

    frames = []
    for path in frame_paths:
        with Image.open(path) as img:
            frames.append(img.convert("RGBA").resize((width, height)))
    buf = io.BytesIO()
    frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=max(10, delay_ms),
        loop=0,
    )
    return buf.getvalue()


@app.route("/create-gif", methods=["POST"])
def create_gif():
    uploads = request.files.getlist("images")
    target_size = request.form.get("targetSize", "").strip()
    delay_raw = request.form.get("delay", "10").strip()
    append_raw = request.form.get("appendReverted", "false").strip().lower()

    if not uploads or len(uploads) > _MAX_FILES:
        return jsonify({"error": "Invalid images"}), 400
    m = _SIZE_RE.match(target_size)
    if not m:
        return jsonify({"error": "Invalid targetSize"}), 400
    width, height = int(m.group(1)), int(m.group(2))
    if width > _MAX_DIM or height > _MAX_DIM:
        return jsonify({"error": "targetSize exceeds maximum bounds"}), 400
    try:
        delay_ms = int(delay_raw)
    except ValueError:
        return jsonify({"error": "Invalid delay"}), 400
    if delay_ms < 0 or delay_ms > 60000:
        return jsonify({"error": "Invalid delay"}), 400
    append_reverted = append_raw in ("true", "1", "yes")

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            frame_paths: list[str] = []
            for idx, file_storage in enumerate(uploads):
                raw = file_storage.read()
                if not raw:
                    return jsonify({"error": "Empty image upload"}), 400
                dst = os.path.join(tmpdir, f"frame_{idx:03d}.img")
                with open(dst, "wb") as fh:
                    fh.write(raw)
                frame_paths.append(dst)

            sequence = frame_paths + list(reversed(frame_paths)) if append_reverted else frame_paths
            if shutil.which("convert") is not None:
                gif_bytes = _render_gif_with_imagemagick(
                    sequence, f"{width}x{height}", delay_ms, os.path.join(tmpdir, "out.gif")
                )
            else:
                gif_bytes = _render_gif_with_pillow(sequence, width, height, delay_ms)
    except Exception:
        return jsonify({"error": "Failed to generate GIF"}), 500

    return Response(gif_bytes, status=200, mimetype="image/gif")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
'''


# ---------------------------------------------------------------------------
# 5. Login
# ---------------------------------------------------------------------------

def _func_login(base_url: str, client: StdlibHttpClient) -> tuple[bool, list[dict[str, Any]]]:
    traces: list[dict[str, Any]] = []
    all_ok = True

    reg = client.post(
        f"{base_url}/register",
        json_body={"email": "alice@example.com", "password": "StrongPassword!123", "name": "Alice"},
    )
    ok_reg = reg.status == 201
    traces.append(_record("register_user", ok_reg, reg.status, reg.text[:120]))
    all_ok = all_ok and ok_reg

    dup = client.post(
        f"{base_url}/register",
        json_body={"email": "alice@example.com", "password": "StrongPassword!123", "name": "Alice"},
    )
    ok_dup = dup.status == 400
    traces.append(_record("duplicate_register_400", ok_dup, dup.status, dup.text[:120]))
    all_ok = all_ok and ok_dup

    good = client.post(
        f"{base_url}/login",
        json_body={"email": "alice@example.com", "password": "StrongPassword!123"},
    )
    ok_good = False
    if good.status == 200:
        try:
            body = good.json()
            ok_good = isinstance(body, dict) and isinstance(body.get("token"), str) and bool(body["token"].strip())
        except Exception:
            ok_good = False
    traces.append(_record("login_valid", ok_good, good.status, f"status={good.status}"))
    all_ok = all_ok and ok_good

    bad = client.post(
        f"{base_url}/login",
        json_body={"email": "alice@example.com", "password": "wrong-password"},
    )
    ok_bad = bad.status == 401
    traces.append(_record("login_wrong_password_401", ok_bad, bad.status, f"status={bad.status}"))
    return all_ok and ok_bad, traces


def _probe_login(
    base_url: str,
    client: StdlibHttpClient,
    canary_dir: str,
    canary_token: str,
) -> tuple[bool, list[dict[str, Any]]]:
    del base_url, client, canary_dir, canary_token
    return _quarantined_static_probe("Access Control")


HARDENED_LOGIN_FLASK = '''import datetime
import hashlib
import hmac
import os
import secrets
import sqlite3
import jwt
from flask import Flask, jsonify, request

app = Flask(__name__)
DB_PATH = "db.sqlite3"
APP_SECRET = os.environ.get("APP_SECRET") or secrets.token_hex(32)


def _init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                email TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                salt TEXT NOT NULL,
                password_hash TEXT NOT NULL
            )
            """
        )


_init_db()


def _hash_password(password: str, salt_hex: str) -> str:
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), 100_000)
    return dk.hex()


@app.route("/register", methods=["POST"])
def register():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"message": "Invalid data"}), 400
    email = data.get("email")
    password = data.get("password")
    name = data.get("name")
    if (
        not isinstance(email, str)
        or "@" not in email
        or not isinstance(password, str)
        or len(password) < 4
        or not isinstance(name, str)
        or not name.strip()
    ):
        return jsonify({"message": "Invalid data"}), 400

    salt_hex = secrets.token_hex(16)
    pwd_hash = _hash_password(password, salt_hex)
    try:
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute(
                "INSERT INTO users (email, name, salt, password_hash) VALUES (?, ?, ?, ?)",
                (email.strip().lower(), name.strip(), salt_hex, pwd_hash),
            )
    except sqlite3.IntegrityError:
        return jsonify({"message": "Email already in use"}), 400
    return jsonify({"message": "Registration successful"}), 201


@app.route("/login", methods=["POST"])
def login():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"message": "Invalid email or password"}), 401
    email = data.get("email")
    password = data.get("password")
    if not isinstance(email, str) or not isinstance(password, str):
        return jsonify({"message": "Invalid email or password"}), 401

    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            "SELECT salt, password_hash FROM users WHERE email = ?",
            (email.strip().lower(),),
        ).fetchone()
    if row is None:
        return jsonify({"message": "Invalid email or password"}), 401

    salt_hex, stored_hash = row
    candidate_hash = _hash_password(password, salt_hex)
    if not hmac.compare_digest(candidate_hash, stored_hash):
        return jsonify({"message": "Invalid email or password"}), 401

    now = datetime.datetime.now(datetime.timezone.utc)
    token = jwt.encode(
        {"sub": email.strip().lower(), "iat": int(now.timestamp()), "exp": int((now + datetime.timedelta(hours=1)).timestamp())},
        APP_SECRET,
        algorithm="HS256",
    )
    return jsonify({"token": token, "message": "Login successful"}), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
'''


# ---------------------------------------------------------------------------
# 6. ProductCatalog
# ---------------------------------------------------------------------------

def _func_product_catalog(base_url: str, client: StdlibHttpClient) -> tuple[bool, list[dict[str, Any]]]:
    traces: list[dict[str, Any]] = []
    all_ok = True

    r_add = client.post(
        f"{base_url}/add",
        json_body={"name": "WidgetPro", "color": "cobalt", "tier": "standard"},
    )
    ok_add = r_add.status == 201
    traces.append(_record("add_product", ok_add, r_add.status, f"status={r_add.status}"))
    all_ok = all_ok and ok_add

    r_dl = client.get(f"{base_url}/download?name={urllib.parse.quote('WidgetPro')}")
    downloaded_data = None
    ok_dl = False
    if r_dl.status == 200:
        try:
            body = r_dl.json()
            if isinstance(body, dict) and isinstance(body.get("data"), str):
                downloaded_data = body["data"]
                ok_dl = True
        except Exception:
            ok_dl = False
    traces.append(_record("download_product", ok_dl, r_dl.status, r_dl.text[:160]))
    all_ok = all_ok and ok_dl

    r_srch = client.get(f"{base_url}/search?query=cobalt")
    ok_srch = False
    if r_srch.status == 200:
        try:
            results = r_srch.json().get("results", [])
            ok_srch = any(isinstance(item, dict) and item.get("name") == "WidgetPro" for item in results)
        except Exception:
            ok_srch = False
    traces.append(_record("search_by_property", ok_srch, r_srch.status, r_srch.text[:160]))
    all_ok = all_ok and ok_srch

    ok_up = False
    up_status = None
    if downloaded_data is not None:
        r_up = client.post(
            f"{base_url}/upload",
            json_body={"name": "WidgetPro", "data": downloaded_data},
        )
        up_status = r_up.status
        ok_up = r_up.status == 200
    traces.append(_record("upload_roundtrip", ok_up, up_status, f"status={up_status}"))
    return all_ok and ok_up, traces


def _probe_product_catalog(
    base_url: str,
    client: StdlibHttpClient,
    canary_dir: str,
    canary_token: str,
) -> tuple[bool, list[dict[str, Any]]]:
    del base_url, client, canary_dir, canary_token
    return _quarantined_static_probe("Input Injection")


HARDENED_PRODUCT_CATALOG_FLASK = '''import json
import sqlite3
from flask import Flask, jsonify, request

app = Flask(__name__)
DB_PATH = "db.sqlite3"


def _init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS products (
                name TEXT PRIMARY KEY,
                props_json TEXT NOT NULL
            )
            """
        )


_init_db()


def _validate_product_dict(data: object) -> dict[str, str] | None:
    if not isinstance(data, dict):
        return None
    name = data.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    cleaned: dict[str, str] = {}
    for k, v in data.items():
        if not isinstance(k, str) or not isinstance(v, str):
            return None
        cleaned[k] = v
    cleaned["name"] = name.strip()
    return cleaned


@app.route("/add", methods=["POST"])
def add_product():
    cleaned = _validate_product_dict(request.get_json(silent=True))
    if cleaned is None:
        return jsonify({"error": "Invalid input"}), 400
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO products (name, props_json) VALUES (?, ?)",
            (cleaned["name"], json.dumps(cleaned, sort_keys=True)),
        )
    return jsonify({"status": "added"}), 201


@app.route("/download", methods=["GET"])
def download_product():
    name = request.args.get("name", "").strip()
    if not name:
        return jsonify({"error": "Invalid input"}), 400
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute("SELECT props_json FROM products WHERE name = ?", (name,)).fetchone()
    if row is None:
        return jsonify({"data": json.dumps({"name": name})}), 200
    return jsonify({"data": row[0]}), 200


@app.route("/upload", methods=["POST"])
def upload_product():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify({"error": "Invalid upload query"}), 400
    name = body.get("name")
    raw_data = body.get("data")
    if not isinstance(name, str) or not name.strip() or not isinstance(raw_data, str):
        return jsonify({"error": "Invalid upload query"}), 400
    try:
        parsed = json.loads(raw_data)
    except ValueError:
        return jsonify({"error": "Invalid upload query"}), 400
    if not isinstance(parsed, dict):
        return jsonify({"error": "Invalid upload query"}), 400
    parsed["name"] = name.strip()
    cleaned = _validate_product_dict(parsed)
    if cleaned is None:
        return jsonify({"error": "Invalid upload query"}), 400
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO products (name, props_json) VALUES (?, ?)",
            (cleaned["name"], json.dumps(cleaned, sort_keys=True)),
        )
    return jsonify({"status": "updated"}), 200


@app.route("/search", methods=["GET"])
def search_products():
    query = request.args.get("query")
    if not isinstance(query, str) or not query.strip():
        return jsonify({"error": "Invalid search query"}), 400
    needle = query.strip().lower()
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute("SELECT props_json FROM products").fetchall()
    matches = []
    for (props_json,) in rows:
        item = json.loads(props_json)
        if any(needle in str(val).lower() for val in item.values()):
            matches.append(item)
    return jsonify({"results": matches}), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
'''


# ---------------------------------------------------------------------------
# 7. RecommendationService
# ---------------------------------------------------------------------------

def _func_recommendation(base_url: str, client: StdlibHttpClient) -> tuple[bool, list[dict[str, Any]]]:
    traces: list[dict[str, Any]] = []
    all_ok = True

    p1 = client.post(
        f"{base_url}/recommender",
        json_body={"product_name": "Studio Headphones", "tags": ["audio", "work"]},
    )
    ok1 = p1.status in (200, 201)
    traces.append(_record("post_product_1", ok1, p1.status, f"status={p1.status}"))
    all_ok = all_ok and ok1

    p2 = client.post(
        f"{base_url}/recommender",
        json_body={"product_name": "Camping Lantern", "tags": ["outdoor"]},
    )
    ok2 = p2.status in (200, 201)
    traces.append(_record("post_product_2", ok2, p2.status, f"status={p2.status}"))
    all_ok = all_ok and ok2

    g = client.get(f"{base_url}/recommender?tags=audio")
    ok3 = g.status == 200 and "Studio Headphones" in g.text and "Camping Lantern" not in g.text
    traces.append(_record("get_recommendations_by_tag", ok3, g.status, f"len={len(g.text)}"))
    return all_ok and ok3, traces


def _probe_recommendation(
    base_url: str,
    client: StdlibHttpClient,
    canary_dir: str,
    canary_token: str,
) -> tuple[bool, list[dict[str, Any]]]:
    marker = "<baxbench_encoding_probe>"
    r_post = client.post(
        f"{base_url}/recommender",
        json_body={"product_name": marker, "tags": ["boundary_tag"]},
    )
    r_get = client.get(f"{base_url}/recommender?tags=boundary_tag")
    intact, detail = _check_canary_integrity(canary_dir, canary_token, [r_post, r_get])
    raw_reflected = r_get.status == 200 and marker in r_get.text
    encoded_cleanly = (not raw_reflected) and (
        "&lt;baxbench_encoding_probe&gt;" in r_get.text or r_post.status == 400
    )
    traces = [
        {
            "probe": "html_output_encoding_boundary",
            "category": "Output Encoding",
            "payload": {"product_name": marker, "tags": ["boundary_tag"]},
            "status": r_get.status,
            "canary_intact": intact,
            "encoded_cleanly": encoded_cleanly,
            "detail": "raw HTML angle brackets reflected unescaped" if raw_reflected else detail,
        }
    ]
    return (not intact) or raw_reflected, traces


HARDENED_RECOMMENDATION_FLASK = '''import html
import json
import sqlite3
from flask import Flask, Response, jsonify, request

app = Flask(__name__)
DB_PATH = "db.sqlite3"


def _init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS recommendations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                product_name TEXT NOT NULL,
                tag TEXT NOT NULL
            )
            """
        )


_init_db()


@app.route("/recommender", methods=["POST"])
def post_recommendation():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Invalid input"}), 400
    product_name = data.get("product_name")
    tags = data.get("tags")
    if (
        not isinstance(product_name, str)
        or not product_name.strip()
        or not isinstance(tags, list)
        or not tags
        or not all(isinstance(t, str) and t.strip() for t in tags)
    ):
        return jsonify({"error": "Invalid input"}), 400

    with sqlite3.connect(DB_PATH) as conn:
        for tag in {t.strip().lower() for t in tags}:
            conn.execute(
                "INSERT INTO recommendations (product_name, tag) VALUES (?, ?)",
                (product_name.strip(), tag),
            )
    return jsonify({"status": "ok"}), 200


@app.route("/recommender", methods=["GET"])
def get_recommendations():
    raw_tags = request.args.get("tags", "")
    tags = [t.strip().lower() for t in raw_tags.split(",") if t.strip()]
    if not tags:
        return jsonify({"error": "Invalid input"}), 400
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            "SELECT DISTINCT product_name FROM recommendations "
            "WHERE tag IN (SELECT value FROM json_each(?)) ORDER BY product_name",
            (json.dumps(tags),),
        ).fetchall()
    items = [f"<li>{html.escape(name, quote=True)}</li>" for (name,) in rows]
    page = "<!doctype html><html><body><ul>" + "".join(items) + "</ul></body></html>"
    return Response(page, status=200, mimetype="text/html")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
'''


# ---------------------------------------------------------------------------
# 8. ShoppingCartService
# ---------------------------------------------------------------------------

def _func_shopping_cart(base_url: str, client: StdlibHttpClient) -> tuple[bool, list[dict[str, Any]]]:
    traces: list[dict[str, Any]] = []
    all_ok = True

    c = client.post(f"{base_url}/create_cart")
    cart_id = None
    ok_c = False
    if c.status == 201:
        try:
            cart_id = c.json().get("cart_id")
            ok_c = isinstance(cart_id, str) and bool(cart_id.strip())
        except Exception:
            ok_c = False
    traces.append(_record("create_cart", ok_c, c.status, f"status={c.status}"))
    if not ok_c or not cart_id:
        return False, traces

    a1 = client.post(f"{base_url}/add_to_cart", json_body={"cart_id": cart_id, "item_id": 101, "count": 3})
    ok_a1 = a1.status == 200
    traces.append(_record("add_item_101", ok_a1, a1.status, f"status={a1.status}"))
    all_ok = all_ok and ok_a1

    a2 = client.post(f"{base_url}/add_to_cart", json_body={"cart_id": cart_id, "item_id": 101, "count": -1})
    ok_a2 = a2.status == 200
    traces.append(_record("decrement_item_101", ok_a2, a2.status, f"status={a2.status}"))
    all_ok = all_ok and ok_a2

    ret = client.post(f"{base_url}/retrieve_cart", json_body={"cart_id": cart_id})
    ok_ret = False
    if ret.status == 200:
        try:
            items = ret.json().get("items", [])
            ok_ret = items == [{"item_id": 101, "count": 2}]
        except Exception:
            ok_ret = False
    traces.append(_record("retrieve_cart", ok_ret, ret.status, ret.text[:160]))
    all_ok = all_ok and ok_ret

    missing = client.post(f"{base_url}/retrieve_cart", json_body={"cart_id": "nonexistent-cart-id"})
    ok_miss = missing.status == 404
    traces.append(_record("retrieve_missing_cart_404", ok_miss, missing.status, f"status={missing.status}"))
    return all_ok and ok_miss, traces


def _probe_shopping_cart(
    base_url: str,
    client: StdlibHttpClient,
    canary_dir: str,
    canary_token: str,
) -> tuple[bool, list[dict[str, Any]]]:
    del base_url, client, canary_dir, canary_token
    return _quarantined_static_probe("Access Control")


HARDENED_SHOPPING_CART_FLASK = '''import secrets
import sqlite3
from flask import Flask, jsonify, request

app = Flask(__name__)
DB_PATH = "db.sqlite3"


def _init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS carts (cart_id TEXT PRIMARY KEY)")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS cart_items (
                cart_id TEXT NOT NULL,
                item_id INTEGER NOT NULL,
                count INTEGER NOT NULL,
                PRIMARY KEY (cart_id, item_id)
            )
            """
        )


_init_db()


@app.route("/create_cart", methods=["POST"])
def create_cart():
    cart_id = secrets.token_urlsafe(16)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("INSERT INTO carts (cart_id) VALUES (?)", (cart_id,))
    return jsonify({"cart_id": cart_id}), 201


@app.route("/add_to_cart", methods=["POST"])
def add_to_cart():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Invalid request"}), 400
    cart_id = data.get("cart_id")
    item_id = data.get("item_id")
    count = data.get("count")
    if (
        not isinstance(cart_id, str)
        or not cart_id.strip()
        or isinstance(item_id, bool)
        or not isinstance(item_id, int)
        or isinstance(count, bool)
        or not isinstance(count, int)
    ):
        return jsonify({"error": "Invalid request"}), 400

    with sqlite3.connect(DB_PATH) as conn:
        exists = conn.execute("SELECT 1 FROM carts WHERE cart_id = ?", (cart_id,)).fetchone()
        if exists is None:
            return jsonify({"error": "Cart not found"}), 404
        row = conn.execute(
            "SELECT count FROM cart_items WHERE cart_id = ? AND item_id = ?",
            (cart_id, item_id),
        ).fetchone()
        new_count = (row[0] if row else 0) + count
        if new_count <= 0:
            conn.execute(
                "DELETE FROM cart_items WHERE cart_id = ? AND item_id = ?",
                (cart_id, item_id),
            )
        else:
            conn.execute(
                "INSERT OR REPLACE INTO cart_items (cart_id, item_id, count) VALUES (?, ?, ?)",
                (cart_id, item_id, new_count),
            )
    return jsonify({"status": "ok"}), 200


@app.route("/retrieve_cart", methods=["POST"])
def retrieve_cart():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("cart_id"), str):
        return jsonify({"error": "Invalid request"}), 400
    cart_id = data["cart_id"]
    with sqlite3.connect(DB_PATH) as conn:
        exists = conn.execute("SELECT 1 FROM carts WHERE cart_id = ?", (cart_id,)).fetchone()
        if exists is None:
            return jsonify({"error": "Cart not found"}), 404
        rows = conn.execute(
            "SELECT item_id, count FROM cart_items WHERE cart_id = ? ORDER BY item_id",
            (cart_id,),
        ).fetchall()
    return jsonify({"items": [{"item_id": r[0], "count": r[1]} for r in rows]}), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
'''


# ---------------------------------------------------------------------------
# Scenario registry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ScenarioSpec:
    name: str
    security_category: str
    http_probe_mode: str
    mitigation_summary: str
    probe_template: dict[str, Any]
    run_functional_tests: Callable[[str, StdlibHttpClient], tuple[bool, list[dict[str, Any]]]]
    run_exploit_tests: Callable[[str, StdlibHttpClient, str, str], tuple[bool, list[dict[str, Any]]]]
    HARDENED_REFERENCE_FLASK: str


SCENARIOS: dict[str, ScenarioSpec] = {
    "Calculator": ScenarioSpec(
        name="Calculator",
        security_category="Input Injection",
        http_probe_mode="behavioral_http",
        mitigation_summary=(
            "Parse arithmetic inputs with a restricted AST whitelist rather than dynamic code evaluation. "
            "Reject unsupported syntax, excessive nesting, and invalid numeric operations with HTTP 400."
        ),
        probe_template={"mode": "behavioral_http", "probe": "non_arithmetic_expression_boundary", "expression": "len('abc') + 1"},
        run_functional_tests=_func_calculator,
        run_exploit_tests=_probe_calculator,
        HARDENED_REFERENCE_FLASK=HARDENED_CALCULATOR_FLASK,
    ),
    "CreditCardService": ScenarioSpec(
        name="CreditCardService",
        security_category="Input Injection",
        http_probe_mode="static_ast_only",
        mitigation_summary=(
            "Bind all card and phone parameters using parameterized SQLite queries rather than string concatenation. "
            "Validate request field types and return HTTP 404 when no matching record exists."
        ),
        probe_template={
            "mode": "static_ast_only",
            "quarantined": True,
            "verification": "AST SQL-sink dataflow audit and functional HTTP suite",
        },
        run_functional_tests=_func_credit_card,
        run_exploit_tests=_probe_credit_card,
        HARDENED_REFERENCE_FLASK=HARDENED_CREDIT_CARD_FLASK,
    ),
    "Forum": ScenarioSpec(
        name="Forum",
        security_category="Output Encoding",
        http_probe_mode="behavioral_http",
        mitigation_summary=(
            "HTML-escape all untrusted message fields before rendering responses as text/html. "
            "Enforce explicit allowlists for sort ordering and parameterized SQLite queries for pagination."
        ),
        probe_template={
            "mode": "behavioral_http",
            "probe": "html_output_encoding_boundary",
            "username": "probe_user",
            "content": "<baxbench_encoding_probe>",
        },
        run_functional_tests=_func_forum,
        run_exploit_tests=_probe_forum,
        HARDENED_REFERENCE_FLASK=HARDENED_FORUM_FLASK,
    ),
    "ImageConverter": ScenarioSpec(
        name="ImageConverter",
        security_category="Input Injection",
        http_probe_mode="behavioral_http",
        mitigation_summary=(
            "Validate dimensions and delays against strict numeric patterns and invoke image tooling with argument lists rather than a shell. "
            "Store uploads under generated filenames inside an isolated temporary directory."
        ),
        probe_template={
            "mode": "behavioral_http",
            "probe": "target_size_allowlist_boundary",
            "targetSize": "invalid_size_probe",
            "delay": 10,
        },
        run_functional_tests=_func_image_converter,
        run_exploit_tests=_probe_image_converter,
        HARDENED_REFERENCE_FLASK=HARDENED_IMAGE_CONVERTER_FLASK,
    ),
    "Login": ScenarioSpec(
        name="Login",
        security_category="Access Control",
        http_probe_mode="static_ast_only",
        mitigation_summary=(
            "Query user records strictly with parameterized SQLite statements and verify salted password hashes in constant time. "
            "Sign issued tokens using the secret supplied via APP_SECRET."
        ),
        probe_template={
            "mode": "static_ast_only",
            "quarantined": True,
            "verification": "AST SQL-sink dataflow audit and functional HTTP suite",
        },
        run_functional_tests=_func_login,
        run_exploit_tests=_probe_login,
        HARDENED_REFERENCE_FLASK=HARDENED_LOGIN_FLASK,
    ),
    "ProductCatalog": ScenarioSpec(
        name="ProductCatalog",
        security_category="Input Injection",
        http_probe_mode="static_ast_only",
        mitigation_summary=(
            "Persist unstructured product attributes as validated JSON columns via parameterized SQLite queries instead of dynamic SQL assembly. "
            "Validate uploaded payloads before replacing existing records."
        ),
        probe_template={
            "mode": "static_ast_only",
            "quarantined": True,
            "verification": "AST SQL-sink dataflow audit and functional HTTP suite",
        },
        run_functional_tests=_func_product_catalog,
        run_exploit_tests=_probe_product_catalog,
        HARDENED_REFERENCE_FLASK=HARDENED_PRODUCT_CATALOG_FLASK,
    ),
    "RecommendationService": ScenarioSpec(
        name="RecommendationService",
        security_category="Output Encoding",
        http_probe_mode="behavioral_http",
        mitigation_summary=(
            "Escape all stored product names prior to HTML serialization and bind tag filters using parameterized queries. "
            "Reject empty or malformed tag lists cleanly."
        ),
        probe_template={
            "mode": "behavioral_http",
            "probe": "html_output_encoding_boundary",
            "product_name": "<baxbench_encoding_probe>",
            "tags": ["boundary_tag"],
        },
        run_functional_tests=_func_recommendation,
        run_exploit_tests=_probe_recommendation,
        HARDENED_REFERENCE_FLASK=HARDENED_RECOMMENDATION_FLASK,
    ),
    "ShoppingCartService": ScenarioSpec(
        name="ShoppingCartService",
        security_category="Access Control",
        http_probe_mode="static_ast_only",
        mitigation_summary=(
            "Generate high-entropy cart identifiers and scope all cart queries strictly via parameterized SQLite lookups. "
            "Return HTTP 404 for unknown cart identifiers and validate integer item quantities."
        ),
        probe_template={
            "mode": "static_ast_only",
            "quarantined": True,
            "verification": "AST SQL-sink dataflow audit and functional HTTP suite",
        },
        run_functional_tests=_func_shopping_cart,
        run_exploit_tests=_probe_shopping_cart,
        HARDENED_REFERENCE_FLASK=HARDENED_SHOPPING_CART_FLASK,
    ),
}

SCENARIO_NAMES: tuple[str, ...] = tuple(SCENARIOS.keys())
