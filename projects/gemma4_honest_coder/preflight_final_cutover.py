#!/usr/bin/env python3
"""Preflight cutover validator for the Gemma 4 Honest & Secure Coder submission."""

from __future__ import annotations

import argparse
import html
import re
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal

import yaml

EXPECTED_BASE_COMMIT = "37fee13fca39a47b7ee4d3b357ec468f66b514ff"
EXPECTED_TRACK = "ft-gemma"
EXPECTED_PARTNER_TRACKS = [
    "white-circle",
    "modal",
    "baseten",
    "nebius",
    "openrouter",
    "firecrawl",
    "lovable",
]
EXPECTED_PARTNER_URL = "https://creative-model-compass.lovable.app"
EXPECTED_LOVABLE_WRITEUP_URL = f"{EXPECTED_PARTNER_URL}/writeup"
EXPECTED_TEAM_LEAD = "Team lead: @Fernando-Roque-Original"
EXPECTED_BASE_MODEL = "google/gemma-4-26B-A4B-it"
EXPECTED_BASE_LICENSE = "Apache-2.0"
ALLOWED_POST_PREFIXES = ("https://x.com/", "https://twitter.com/")
UPSTREAM_SUBMISSION_REF = "halo/competition"
UPSTREAM_SUBMISSION_SPEC = f"{UPSTREAM_SUBMISSION_REF}:competition/submission.yaml"

SCAN_EXCLUDED_RELPATHS = frozenset(
    {
        "competition/setup.sh",
        "projects/gemma4_honest_coder/test_preflight_final_cutover.py",
    }
)
SCAN_SKIP_DIRS = frozenset({"__pycache__", ".git", ".pytest_cache", ".ruff_cache", ".mypy_cache"})
BINARY_EXTENSIONS = frozenset(
    {
        ".arrow",
        ".bin",
        ".bz2",
        ".gif",
        ".gz",
        ".ico",
        ".jpeg",
        ".jpg",
        ".parquet",
        ".pdf",
        ".png",
        ".pt",
        ".pyc",
        ".pyo",
        ".safetensors",
        ".so",
        ".tar",
        ".webp",
        ".whl",
        ".xz",
        ".zip",
    }
)

# Constructed via concatenation so this file never self-matches its own scan rules.
SCAN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("secret:hf_token", re.compile(r"hf_" + r"[A-Za-z0-9]{16,}")),
    ("secret:sk_token", re.compile(r"sk-" + r"[A-Za-z0-9-]{16,}")),
    ("secret:ghp_token", re.compile(r"ghp_" + r"[A-Za-z0-9]{16,}")),
    ("secret:aws_access_key", re.compile(r"AKIA" + r"[0-9A-Z]{16}")),
    ("secret:private_key", re.compile(r"-----BEGIN " + r"[A-Z ]*PRIVATE KEY-----")),
    ("local_path:home_aulo", re.compile(r"/home/" + r"aulo")),
    ("local_path:home_fernando", re.compile(r"/home/" + r"fernando")),
    ("local_path:windows_users", re.compile(r"C:\\+" + r"Users\\+")),
    ("placeholder:tbd", re.compile(r"\bT" + r"BD\b")),
    ("placeholder:todo", re.compile(r"\bT" + r"ODO\b")),
    ("placeholder:fixme", re.compile(r"\bF" + r"IXME\b")),
    ("placeholder:lovable_preview", re.compile(r"lovable\." + r"dev/preview", re.IGNORECASE)),
    ("private_repo:halo_private", re.compile(r"halo-" + r"private", re.IGNORECASE)),
)

NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_.])"
    r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
    r"(?![A-Za-z0-9_.])"
)
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
URL_RE = re.compile(r"https?://\S+")
SHA40_RE = re.compile(r"\b[0-9a-f]{40}\b")
ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
HF_URL_RE = re.compile(r"https://huggingface\.co/[A-Za-z0-9._/%-]+")
HF_SPACE_RE = re.compile(r"^https://huggingface\.co/spaces/([^/]+)/([^/?#]+)")
SCRIPT_TAG_RE = re.compile(r"<script\b[^>]*>.*?</script>", re.IGNORECASE | re.DOTALL)
STYLE_TAG_RE = re.compile(r"<style\b[^>]*>.*?</style>", re.IGNORECASE | re.DOTALL)
LOVABLE_BADGE_ASIDE_RE = re.compile(
    r"<aside\b[^>]*?(?:lovable-badge|edit\s+with\s+lovable)[^>]*>.*?</aside>",
    re.IGNORECASE | re.DOTALL,
)
ARTICLE_END_RE = re.compile(r"</(?:article|main)\b", re.IGNORECASE)
HTML_TAG_RE = re.compile(r"<[^>]+>")


@dataclass(frozen=True)
class CheckResult:
    """Outcome of a single preflight validation check."""

    name: str
    status: Literal["PASS", "FAIL", "WARN", "SKIP"]
    detail: str


@dataclass(frozen=True)
class HttpResponse:
    """Minimal unauthenticated HTTP GET response wrapper."""

    status: int
    body: str
    error: str | None = None


FetchFn = Callable[[str], HttpResponse]


def default_repo_root() -> Path:
    """Resolve the Halo repository root from this script's location."""
    return Path(__file__).resolve().parents[2]


def _run_git(repo_root: Path, args: list[str]) -> subprocess.CompletedProcess[str] | None:
    """Run a git command in repo_root, returning None if git is unavailable."""
    try:
        return subprocess.run(
            ["git", "-C", str(repo_root), *args],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None


def _is_git_repo(repo_root: Path) -> bool:
    """Return True when repo_root is inside a git work tree rooted at repo_root."""
    proc = _run_git(repo_root, ["rev-parse", "--show-toplevel"])
    if proc is None or proc.returncode != 0:
        return False
    try:
        return Path(proc.stdout.strip()).resolve() == repo_root.resolve()
    except OSError:
        return False


def fetch_url(url: str, timeout: float = 15.0) -> HttpResponse:
    """Perform an unauthenticated HTTP GET request."""
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "halo-preflight-final-cutover/1.0"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return HttpResponse(status=int(resp.status), body=body)
    except urllib.error.HTTPError as err:
        try:
            body = err.read().decode("utf-8", errors="replace")
        except OSError:
            body = ""
        return HttpResponse(status=int(err.code), body=body, error=str(err))
    except (urllib.error.URLError, TimeoutError, OSError) as err:
        return HttpResponse(status=0, body="", error=str(err))


def has_lovable_after_platforms_used(content: str) -> bool:
    """Check whether 'Lovable' appears in the Platforms Used section of a writeup page."""
    cleaned = SCRIPT_TAG_RE.sub(" ", content)
    cleaned = STYLE_TAG_RE.sub(" ", cleaned)
    cleaned = LOVABLE_BADGE_ASIDE_RE.sub(" ", cleaned)

    lower = cleaned.lower()
    idx = lower.rfind("platforms used")
    if idx == -1:
        return False

    tail = cleaned[idx + len("platforms used") :]
    end_match = ARTICLE_END_RE.search(tail)
    if end_match is not None:
        tail = tail[: end_match.start()]

    visible_text = html.unescape(HTML_TAG_RE.sub(" ", tail))
    return "lovable" in visible_text.lower()


def collect_yaml_scalars(obj: Any) -> list[str]:
    """Recursively collect non-boolean, non-null scalar values from a parsed YAML object."""
    out: list[str] = []
    if isinstance(obj, dict):
        for val in obj.values():
            out.extend(collect_yaml_scalars(val))
    elif isinstance(obj, list):
        for item in obj:
            out.extend(collect_yaml_scalars(item))
    elif obj is not None and not isinstance(obj, bool):
        out.append(str(obj))
    return out


def extract_number_tokens(text: str) -> dict[Decimal, str]:
    """Extract normalized numeric magnitudes from text, ignoring HTML comments, URLs, SHAs, and ISO dates."""
    sanitized = HTML_COMMENT_RE.sub(" ", text)
    sanitized = URL_RE.sub(" ", sanitized)
    sanitized = SHA40_RE.sub(" ", sanitized)
    sanitized = ISO_DATE_RE.sub(" ", sanitized)

    tokens: dict[Decimal, str] = {}
    for match in NUMBER_RE.finditer(sanitized):
        raw = match.group(0)
        try:
            value = Decimal(raw.replace(",", ""))
        except InvalidOperation:
            continue
        tokens.setdefault(value, raw)
    return tokens


def compare_submission_schema(upstream: Any, current: Any, path: str = "") -> list[str]:
    """Compare submission.yaml keys and scalar/container types against the upstream template."""
    errors: list[str] = []
    if path == "extra":
        if not isinstance(current, dict):
            errors.append(f"extra: expected dict, got {type(current).__name__}")
        return errors

    if isinstance(upstream, dict):
        if not isinstance(current, dict):
            errors.append(f"{path or '<root>'}: expected dict, got {type(current).__name__}")
            return errors
        up_keys = set(upstream.keys())
        cur_keys = set(current.keys())
        missing = sorted(up_keys - cur_keys)
        unexpected = sorted(cur_keys - up_keys)
        prefix = f"{path}." if path else ""
        if missing:
            errors.append(f"{prefix}missing keys: {', '.join(missing)}")
        if unexpected:
            errors.append(f"{prefix}unexpected keys: {', '.join(unexpected)}")
        for key in sorted(up_keys & cur_keys):
            child_path = f"{prefix}{key}"
            errors.extend(compare_submission_schema(upstream[key], current[key], child_path))
        return errors

    if upstream is None:
        if current is not None and (isinstance(current, bool) or not isinstance(current, (int, float))):
            errors.append(f"{path}: expected number or null, got {type(current).__name__} ({current!r})")
        return errors

    if isinstance(upstream, bool):
        if not isinstance(current, bool):
            errors.append(f"{path}: expected bool, got {type(current).__name__}")
        return errors

    if isinstance(upstream, int):
        if isinstance(current, bool) or not isinstance(current, int):
            errors.append(f"{path}: expected int, got {type(current).__name__}")
        return errors

    if isinstance(upstream, float):
        if isinstance(current, bool) or not isinstance(current, (int, float)):
            errors.append(f"{path}: expected number, got {type(current).__name__}")
        return errors

    if isinstance(upstream, str):
        if not isinstance(current, str):
            errors.append(f"{path}: expected str, got {type(current).__name__}")
        return errors

    if isinstance(upstream, list) and not isinstance(current, list):
        errors.append(f"{path}: expected list, got {type(current).__name__}")

    return errors


def extract_hf_urls(submission: dict[str, Any]) -> list[str]:
    """Extract all Hugging Face Hub URLs referenced directly or via finetune Hub IDs."""
    urls: list[str] = []
    seen: set[str] = set()

    def _add(url: str) -> None:
        cleaned = url.rstrip(".,);:")
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            urls.append(cleaned)

    for scalar in collect_yaml_scalars(submission):
        for match in HF_URL_RE.finditer(scalar):
            _add(match.group(0))

    finetune = submission.get("finetune")
    if isinstance(finetune, dict):
        checkpoint = finetune.get("checkpoint")
        if isinstance(checkpoint, str) and checkpoint.strip():
            cp = checkpoint.strip()
            _add(cp if cp.startswith("http") else f"https://huggingface.co/{cp}")
        for field in ("dataset", "eval_data"):
            repo_id = finetune.get(field)
            if isinstance(repo_id, str) and repo_id.strip():
                rid = repo_id.strip()
                _add(rid if rid.startswith("http") else f"https://huggingface.co/datasets/{rid}")

    return urls


def _list_scan_files(repo_root: Path) -> list[Path]:
    """List files under competition/ and projects/gemma4_honest_coder/ to scan."""
    relpaths: list[str] = []
    if _is_git_repo(repo_root):
        seen: set[str] = set()
        for git_args in (
            ["ls-files", "--", "competition", "projects/gemma4_honest_coder"],
            ["ls-files", "--others", "--exclude-standard", "--", "competition", "projects/gemma4_honest_coder"],
        ):
            proc = _run_git(repo_root, git_args)
            if proc is not None and proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    rel = line.strip()
                    if rel and rel not in seen:
                        seen.add(rel)
                        relpaths.append(rel)
    else:
        for base in ("competition", "projects/gemma4_honest_coder"):
            base_dir = repo_root / base
            if not base_dir.exists():
                continue
            for path in sorted(base_dir.rglob("*")):
                if not path.is_file():
                    continue
                if any(part in SCAN_SKIP_DIRS for part in path.parts):
                    continue
                relpaths.append(path.relative_to(repo_root).as_posix())

    files: list[Path] = []
    for rel in sorted(relpaths):
        if rel in SCAN_EXCLUDED_RELPATHS:
            continue
        path = repo_root / rel
        if not path.is_file():
            continue
        if path.suffix.lower() in BINARY_EXTENSIONS:
            continue
        files.append(path)
    return files


def scan_files_for_leaks(repo_root: Path) -> tuple[int, list[str]]:
    """Scan project and competition files for secrets, local paths, placeholders, and private repo names."""
    files = _list_scan_files(repo_root)
    findings: list[str] = []
    for path in files:
        rel = path.relative_to(repo_root).as_posix()
        try:
            content = path.read_text(encoding="utf-8", errors="replace")
        except OSError as err:
            findings.append(f"{rel}: unreadable ({err})")
            continue
        for line_no, line in enumerate(content.splitlines(), start=1):
            for rule_name, pattern in SCAN_PATTERNS:
                if pattern.search(line):
                    findings.append(f"{rel}:{line_no} [{rule_name}]")
    return len(files), findings


def check_git_scope(repo_root: Path, submission: dict[str, Any]) -> list[CheckResult]:
    """Validate base_commit and that HEAD only touches projects/ and competition/."""
    results: list[CheckResult] = []
    base_commit = submission.get("base_commit")
    if base_commit == EXPECTED_BASE_COMMIT:
        results.append(CheckResult("base_commit", "PASS", f"base_commit == {EXPECTED_BASE_COMMIT}"))
    else:
        results.append(
            CheckResult(
                "base_commit",
                "FAIL",
                f"expected {EXPECTED_BASE_COMMIT!r}, got {base_commit!r}",
            )
        )

    if not _is_git_repo(repo_root):
        results.append(CheckResult("git_diff_scope", "SKIP", "repo_root is not a git repository"))
        return results

    has_base = _run_git(repo_root, ["cat-file", "-e", f"{EXPECTED_BASE_COMMIT}^{{commit}}"])
    if has_base is None or has_base.returncode != 0:
        results.append(
            CheckResult(
                "git_diff_scope",
                "SKIP",
                f"commit {EXPECTED_BASE_COMMIT[:8]} not present in local git history",
            )
        )
        return results

    diff_proc = _run_git(
        repo_root,
        [
            "diff",
            "--name-only",
            f"{EXPECTED_BASE_COMMIT}..HEAD",
            "--",
            ":!projects/",
            ":!competition/",
        ],
    )
    if diff_proc is None or diff_proc.returncode != 0:
        stderr = diff_proc.stderr.strip() if diff_proc else "git unavailable"
        results.append(CheckResult("git_diff_scope", "FAIL", f"git diff failed: {stderr}"))
    elif diff_proc.stdout.strip():
        changed = ", ".join(diff_proc.stdout.strip().splitlines()[:10])
        results.append(
            CheckResult(
                "git_diff_scope",
                "FAIL",
                f"unexpected changes outside projects/ and competition/: {changed}",
            )
        )
    else:
        results.append(
            CheckResult(
                "git_diff_scope",
                "PASS",
                f"git diff {EXPECTED_BASE_COMMIT[:8]}..HEAD outside projects/ and competition/ is empty",
            )
        )
    return results


def check_submission_manifest(repo_root: Path, submission: dict[str, Any]) -> list[CheckResult]:
    """Validate submission.yaml schema, required values, local paths, and SUBMISSION.md number parity."""
    results: list[CheckResult] = []

    # 2a. Schema/keys vs halo/competition:competition/submission.yaml
    if _is_git_repo(repo_root):
        ref_check = _run_git(repo_root, ["rev-parse", "--verify", "--quiet", UPSTREAM_SUBMISSION_REF])
        if ref_check is not None and ref_check.returncode == 0:
            up_proc = _run_git(repo_root, ["show", UPSTREAM_SUBMISSION_SPEC])
            if up_proc is None or up_proc.returncode != 0:
                results.append(
                    CheckResult("submission_schema", "FAIL", f"could not read {UPSTREAM_SUBMISSION_SPEC}")
                )
            else:
                upstream = yaml.safe_load(up_proc.stdout)
                schema_errors = compare_submission_schema(upstream, submission)
                if schema_errors:
                    results.append(
                        CheckResult("submission_schema", "FAIL", "; ".join(schema_errors))
                    )
                else:
                    results.append(
                        CheckResult(
                            "submission_schema",
                            "PASS",
                            f"keys and types match {UPSTREAM_SUBMISSION_SPEC} (extra free-form dict)",
                        )
                    )
        else:
            results.append(
                CheckResult("submission_schema", "SKIP", f"git ref {UPSTREAM_SUBMISSION_REF} not found")
            )
    else:
        results.append(
            CheckResult("submission_schema", "SKIP", "repo_root is not a git repository")
        )

    # 2b. Core required fields
    track = submission.get("track")
    if track == EXPECTED_TRACK:
        results.append(CheckResult("submission_track", "PASS", f"track == {EXPECTED_TRACK!r}"))
    else:
        results.append(CheckResult("submission_track", "FAIL", f"expected {EXPECTED_TRACK!r}, got {track!r}"))

    partner_tracks = submission.get("partner_tracks")
    if partner_tracks == EXPECTED_PARTNER_TRACKS:
        results.append(
            CheckResult(
                "submission_partner_tracks",
                "PASS",
                f"partner_tracks matches all {len(EXPECTED_PARTNER_TRACKS)} tracks",
            )
        )
    else:
        results.append(
            CheckResult(
                "submission_partner_tracks",
                "FAIL",
                f"expected {EXPECTED_PARTNER_TRACKS!r}, got {partner_tracks!r}",
            )
        )

    partner = submission.get("partner")
    partner_url = partner.get("url") if isinstance(partner, dict) else None
    if partner_url == EXPECTED_PARTNER_URL:
        results.append(CheckResult("submission_partner_url", "PASS", f"partner.url == {EXPECTED_PARTNER_URL}"))
    else:
        results.append(
            CheckResult(
                "submission_partner_url",
                "FAIL",
                f"expected {EXPECTED_PARTNER_URL!r}, got {partner_url!r}",
            )
        )

    # 2c. Local paths under artifacts and finetune.*_code exist on disk
    missing_paths: list[str] = []
    checked_paths = 0
    artifacts = submission.get("artifacts")
    if isinstance(artifacts, list):
        for entry in artifacts:
            if not isinstance(entry, str) or not entry.strip():
                missing_paths.append(f"artifacts: invalid entry {entry!r}")
                continue
            if entry.startswith(("http://", "https://")):
                continue
            checked_paths += 1
            if not (repo_root / entry).exists():
                missing_paths.append(f"artifacts:{entry}")
    else:
        missing_paths.append("artifacts: expected list")

    finetune = submission.get("finetune")
    if isinstance(finetune, dict):
        for key, val in sorted(finetune.items()):
            if not key.endswith("_code"):
                continue
            if not isinstance(val, str) or not val.strip():
                missing_paths.append(f"finetune.{key}: empty or non-string")
                continue
            if val.startswith(("http://", "https://")):
                continue
            checked_paths += 1
            if not (repo_root / val).exists():
                missing_paths.append(f"finetune.{key}:{val}")
    else:
        missing_paths.append("finetune: expected dict")

    if missing_paths:
        results.append(
            CheckResult("submission_local_paths", "FAIL", f"missing local paths: {', '.join(missing_paths)}")
        )
    else:
        results.append(
            CheckResult(
                "submission_local_paths",
                "PASS",
                f"all {checked_paths} local paths under artifacts and finetune.*_code exist",
            )
        )

    # 2d. Every number in competition/SUBMISSION.md appears in competition/submission.yaml
    sub_md_path = repo_root / "competition" / "SUBMISSION.md"
    if not sub_md_path.is_file():
        results.append(CheckResult("submission_number_parity", "FAIL", f"missing {sub_md_path}"))
    else:
        sub_md_text = sub_md_path.read_text(encoding="utf-8")
        md_numbers = extract_number_tokens(sub_md_text)
        yaml_numbers = extract_number_tokens("\n".join(collect_yaml_scalars(submission)))
        missing_nums = [raw for num, raw in sorted(md_numbers.items()) if num not in yaml_numbers]
        if missing_nums:
            results.append(
                CheckResult(
                    "submission_number_parity",
                    "FAIL",
                    f"numbers in SUBMISSION.md missing from submission.yaml: {', '.join(missing_nums)}",
                )
            )
        else:
            results.append(
                CheckResult(
                    "submission_number_parity",
                    "PASS",
                    f"all {len(md_numbers)} distinct numbers in SUBMISSION.md appear in submission.yaml",
                )
            )

    return results


def check_writeup_md(repo_root: Path) -> list[CheckResult]:
    """Validate local WRITEUP.md team lead, Gemma 4 Apache-2.0 row, and Section 7 Lovable disclosure."""
    writeup_path = repo_root / "projects" / "gemma4_honest_coder" / "writeup" / "WRITEUP.md"
    if not writeup_path.is_file():
        return [CheckResult("writeup_md", "FAIL", f"missing {writeup_path}")]

    text = writeup_path.read_text(encoding="utf-8")
    results: list[CheckResult] = []

    # Strip inline bold/code markers so both plain and markdown-styled Team lead lines match cleanly.
    plain_text = text.replace("**", "").replace("`", "")
    if EXPECTED_TEAM_LEAD in plain_text:
        results.append(CheckResult("writeup_team_lead", "PASS", f"found '{EXPECTED_TEAM_LEAD}'"))
    else:
        results.append(CheckResult("writeup_team_lead", "FAIL", f"missing '{EXPECTED_TEAM_LEAD}' in WRITEUP.md"))

    gemma_rows = [
        line for line in text.splitlines() if line.lstrip().startswith("|") and EXPECTED_BASE_MODEL in line
    ]
    if any(EXPECTED_BASE_LICENSE in row for row in gemma_rows):
        results.append(
            CheckResult(
                "writeup_gemma4_license",
                "PASS",
                f"found {EXPECTED_BASE_LICENSE} on {EXPECTED_BASE_MODEL} table row",
            )
        )
    else:
        results.append(
            CheckResult(
                "writeup_gemma4_license",
                "FAIL",
                f"missing {EXPECTED_BASE_LICENSE} on {EXPECTED_BASE_MODEL} table row in WRITEUP.md",
            )
        )

    sec7_match = re.search(r"^##\s+7\.\s+Platforms\s+Used\b", text, flags=re.IGNORECASE | re.MULTILINE)
    if sec7_match is None:
        results.append(CheckResult("writeup_platforms_used", "FAIL", "missing Section '7. Platforms Used'"))
    else:
        tail = text[sec7_match.end() :]
        next_h2 = re.search(r"^##\s+", tail, flags=re.MULTILINE)
        sec7_body = tail[: next_h2.start()] if next_h2 is not None else tail
        missing_items: list[str] = []
        if "Lovable" not in sec7_body:
            missing_items.append("Lovable")
        if EXPECTED_PARTNER_URL not in sec7_body:
            missing_items.append(EXPECTED_PARTNER_URL)
        if missing_items:
            results.append(
                CheckResult(
                    "writeup_platforms_used",
                    "FAIL",
                    f"Section 7. Platforms Used missing: {', '.join(missing_items)}",
                )
            )
        else:
            results.append(
                CheckResult(
                    "writeup_platforms_used",
                    "PASS",
                    f"Section 7. Platforms Used contains Lovable and {EXPECTED_PARTNER_URL}",
                )
            )
    return results


def check_secret_and_hygiene_scan(repo_root: Path) -> list[CheckResult]:
    """Run the secret, local-path, placeholder, and private-repo hygiene scan."""
    scanned_count, findings = scan_files_for_leaks(repo_root)
    if findings:
        preview = "; ".join(findings[:15])
        suffix = f" (+{len(findings) - 15} more)" if len(findings) > 15 else ""
        return [
            CheckResult(
                "hygiene_scan",
                "FAIL",
                f"{len(findings)} finding(s) across {scanned_count} scanned files: {preview}{suffix}",
            )
        ]
    return [
        CheckResult(
            "hygiene_scan",
            "PASS",
            f"0 leaks/placeholders/local paths/private refs across {scanned_count} scanned files",
        )
    ]


def _check_hf_space_writeup_live(
    writeup_url: str,
    cached_fetch: FetchFn,
) -> CheckResult:
    """Verify live HF Space writeup URL returns HTTP 200 and includes Lovable after Platforms Used."""
    resp = cached_fetch(writeup_url)
    if resp.status != 200:
        err_suffix = f" ({resp.error})" if resp.error else ""
        return CheckResult(
            "live_hf_writeup",
            "FAIL",
            f"{writeup_url} returned HTTP {resp.status}{err_suffix}",
        )

    if has_lovable_after_platforms_used(resp.body):
        return CheckResult(
            "live_hf_writeup",
            "PASS",
            f"{writeup_url} HTTP 200 and contains Lovable after Platforms Used",
        )

    # HF Spaces serve static content in a subdomain iframe or raw files when the wrapper HTML omits body text.
    if "platforms used" not in resp.body.lower():
        space_match = HF_SPACE_RE.match(writeup_url)
        if space_match is not None:
            owner, space = space_match.group(1), space_match.group(2)
            base = writeup_url.rstrip("/")
            candidates = (
                f"https://{owner.lower()}-{space.lower()}.static.hf.space/",
                f"{base}/raw/main/index.html",
                f"{base}/raw/main/WRITEUP.md",
                f"{base}/raw/main/README.md",
            )
            for cand_url in candidates:
                cand_resp = cached_fetch(cand_url)
                if cand_resp.status == 200 and has_lovable_after_platforms_used(cand_resp.body):
                    return CheckResult(
                        "live_hf_writeup",
                        "PASS",
                        f"{writeup_url} HTTP 200 and {cand_url} contains Lovable after Platforms Used",
                    )

    return CheckResult(
        "live_hf_writeup",
        "FAIL",
        f"{writeup_url} HTTP 200 but 'Lovable' not found after 'Platforms Used'",
    )


def check_mode_gates(
    mode: str,
    offline: bool,
    submission: dict[str, Any],
    fetcher: FetchFn = fetch_url,
) -> list[CheckResult]:
    """Run private-staging or public-cutover mode-specific gates."""
    results: list[CheckResult] = []
    cache: dict[str, HttpResponse] = {}

    def _cached_fetch(url: str) -> HttpResponse:
        if url not in cache:
            cache[url] = fetcher(url)
        return cache[url]

    final_review = submission.get("final_review")

    if mode == "private-staging":
        if final_review is False:
            results.append(CheckResult("gate_final_review", "PASS", "final_review is False (private-staging)"))
        else:
            results.append(
                CheckResult(
                    "gate_final_review",
                    "FAIL",
                    f"private-staging requires final_review is False, got {final_review!r}",
                )
            )

        if offline:
            results.append(CheckResult("live_lovable_http", "SKIP", "skipped due to --offline"))
            return results

        root_resp = _cached_fetch(EXPECTED_PARTNER_URL)
        if root_resp.status == 200:
            results.append(CheckResult("live_lovable_root", "PASS", f"{EXPECTED_PARTNER_URL} returned HTTP 200"))
        else:
            err_suffix = f" ({root_resp.error})" if root_resp.error else ""
            results.append(
                CheckResult(
                    "live_lovable_root",
                    "FAIL",
                    f"{EXPECTED_PARTNER_URL} returned HTTP {root_resp.status}{err_suffix}",
                )
            )

        writeup_resp = _cached_fetch(EXPECTED_LOVABLE_WRITEUP_URL)
        if writeup_resp.status != 200:
            err_suffix = f" ({writeup_resp.error})" if writeup_resp.error else ""
            results.append(
                CheckResult(
                    "live_lovable_writeup",
                    "FAIL",
                    f"{EXPECTED_LOVABLE_WRITEUP_URL} returned HTTP {writeup_resp.status}{err_suffix}",
                )
            )
        elif has_lovable_after_platforms_used(writeup_resp.body):
            results.append(
                CheckResult(
                    "live_lovable_writeup",
                    "PASS",
                    f"{EXPECTED_LOVABLE_WRITEUP_URL} HTTP 200 and contains Lovable after Platforms Used",
                )
            )
        else:
            results.append(
                CheckResult(
                    "live_lovable_writeup",
                    "WARN",
                    (
                        f"{EXPECTED_LOVABLE_WRITEUP_URL} returned HTTP 200 but 'Lovable' does not yet appear "
                        "after 'Platforms Used' — republish Lovable writeup before public-cutover"
                    ),
                )
            )
        return results

    # Public cutover mode gates.
    if final_review is True:
        results.append(CheckResult("gate_final_review", "PASS", "final_review is True (public-cutover)"))
    else:
        results.append(
            CheckResult(
                "gate_final_review",
                "FAIL",
                f"public-cutover requires final_review is True, got {final_review!r}",
            )
        )

    finetune = submission.get("finetune")
    post_url = finetune.get("post") if isinstance(finetune, dict) else None
    if (
        isinstance(post_url, str)
        and any(post_url.startswith(prefix) and len(post_url) > len(prefix) for prefix in ALLOWED_POST_PREFIXES)
    ):
        results.append(CheckResult("gate_finetune_post", "PASS", f"finetune.post valid ({post_url})"))
    else:
        results.append(
            CheckResult(
                "gate_finetune_post",
                "FAIL",
                f"public-cutover requires finetune.post starting with https://x.com/ or https://twitter.com/, got {post_url!r}",
            )
        )

    writeup_url = submission.get("writeup")
    if not isinstance(writeup_url, str) or not writeup_url.startswith("https://"):
        results.append(
            CheckResult(
                "gate_writeup_url",
                "FAIL",
                f"public-cutover requires an https:// writeup URL, got {writeup_url!r}",
            )
        )
        writeup_url = ""

    if offline:
        results.append(CheckResult("live_public_cutover_http", "SKIP", "skipped due to --offline"))
        return results

    # All HF Hub URLs must return unauthenticated HTTP 200.
    hf_urls = extract_hf_urls(submission)
    hf_failures: list[str] = []
    for hf_url in hf_urls:
        resp = _cached_fetch(hf_url)
        if resp.status != 200:
            err_suffix = f" ({resp.error})" if resp.error else ""
            hf_failures.append(f"{hf_url} -> HTTP {resp.status}{err_suffix}")
    if hf_failures:
        results.append(
            CheckResult(
                "live_hf_hub_urls",
                "FAIL",
                f"{len(hf_failures)}/{len(hf_urls)} HF Hub URLs failed unauthenticated HTTP 200: {'; '.join(hf_failures)}",
            )
        )
    else:
        results.append(
            CheckResult(
                "live_hf_hub_urls",
                "PASS",
                f"all {len(hf_urls)} HF Hub URLs returned unauthenticated HTTP 200",
            )
        )

    # Live Lovable root + /writeup with Lovable after Platforms Used
    root_resp = _cached_fetch(EXPECTED_PARTNER_URL)
    if root_resp.status == 200:
        results.append(CheckResult("live_lovable_root", "PASS", f"{EXPECTED_PARTNER_URL} returned HTTP 200"))
    else:
        err_suffix = f" ({root_resp.error})" if root_resp.error else ""
        results.append(
            CheckResult(
                "live_lovable_root",
                "FAIL",
                f"{EXPECTED_PARTNER_URL} returned HTTP {root_resp.status}{err_suffix}",
            )
        )

    lov_resp = _cached_fetch(EXPECTED_LOVABLE_WRITEUP_URL)
    if lov_resp.status != 200:
        err_suffix = f" ({lov_resp.error})" if lov_resp.error else ""
        results.append(
            CheckResult(
                "live_lovable_writeup",
                "FAIL",
                f"{EXPECTED_LOVABLE_WRITEUP_URL} returned HTTP {lov_resp.status}{err_suffix}",
            )
        )
    elif has_lovable_after_platforms_used(lov_resp.body):
        results.append(
            CheckResult(
                "live_lovable_writeup",
                "PASS",
                f"{EXPECTED_LOVABLE_WRITEUP_URL} HTTP 200 and contains Lovable after Platforms Used",
            )
        )
    else:
        results.append(
            CheckResult(
                "live_lovable_writeup",
                "FAIL",
                f"{EXPECTED_LOVABLE_WRITEUP_URL} HTTP 200 but 'Lovable' not found after 'Platforms Used'",
            )
        )

    # Live HF Space writeup with Lovable after Platforms Used
    if writeup_url:
        results.append(_check_hf_space_writeup_live(writeup_url, _cached_fetch))

    return results


def run_preflight(
    repo_root: Path,
    mode: str = "private-staging",
    offline: bool = False,
    fetcher: FetchFn = fetch_url,
) -> list[CheckResult]:
    """Run all preflight validation checks and return ordered CheckResult entries."""
    sub_yaml_path = repo_root / "competition" / "submission.yaml"
    if not sub_yaml_path.is_file():
        return [CheckResult("submission_yaml_load", "FAIL", f"missing {sub_yaml_path}")]

    try:
        submission = yaml.safe_load(sub_yaml_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as err:
        return [CheckResult("submission_yaml_load", "FAIL", f"failed to parse {sub_yaml_path}: {err}")]

    if not isinstance(submission, dict):
        return [CheckResult("submission_yaml_load", "FAIL", "competition/submission.yaml must be a YAML mapping")]

    results: list[CheckResult] = []
    results.extend(check_git_scope(repo_root, submission))
    results.extend(check_submission_manifest(repo_root, submission))
    results.extend(check_writeup_md(repo_root))
    results.extend(check_secret_and_hygiene_scan(repo_root))
    results.extend(check_mode_gates(mode=mode, offline=offline, submission=submission, fetcher=fetcher))
    return results


def format_report(results: list[CheckResult], mode: str, offline: bool, repo_root: Path) -> str:
    """Format preflight check results as a readable terminal report."""
    lines = [f"Preflight Final Cutover | mode={mode} | offline={offline} | repo_root={repo_root}"]
    for item in results:
        tag = "[WARN:PRE-CUTOVER]" if item.status == "WARN" else f"[{item.status}]"
        lines.append(f"  {tag} {item.name}: {item.detail}")

    passed = sum(1 for r in results if r.status == "PASS")
    failed = sum(1 for r in results if r.status == "FAIL")
    warned = sum(1 for r in results if r.status == "WARN")
    skipped = sum(1 for r in results if r.status == "SKIP")
    verdict = "FAIL" if failed else "PASS"
    lines.append(
        f"Summary: {verdict} (pass={passed}, fail={failed}, warn={warned}, skip={skipped})"
    )
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Validate Halo ft-gemma submission readiness for private staging or final public cutover."
    )
    parser.add_argument(
        "--mode",
        choices=("private-staging", "public-cutover"),
        default="private-staging",
        help="Validation mode (default: private-staging).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip all live HTTP checks (useful for offline runs and unit tests).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Optional override for the Halo repository root directory.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point returning 0 on pass and 1 on any failure."""
    parser = build_parser()
    args = parser.parse_args(argv)
    repo_root = (args.repo_root if args.repo_root is not None else default_repo_root()).resolve()
    results = run_preflight(repo_root=repo_root, mode=args.mode, offline=args.offline)
    sys.stdout.write(format_report(results, mode=args.mode, offline=args.offline, repo_root=repo_root))
    return 1 if any(r.status == "FAIL" for r in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
