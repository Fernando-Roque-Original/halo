"""Hardening and safe-bundle layer for the strictly replay-only public HF Space Arena.

Enforces closed scenario whitelisting, safe JSON bundle path/symlink validation,
and permanently replay-only execution (zero live untrusted code execution on the host).
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import secrets
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger(__name__)

DEFAULT_CLIENT_MAX_PER_MINUTE = 5
DEFAULT_GLOBAL_MAX_PER_HOUR = 30
DEFAULT_LIVE_TIMEOUT_SECONDS = 12.0
DEFAULT_MAX_CLIENT_BUCKETS = 4096
MAX_BUNDLE_BYTES = 10 * 1024 * 1024

_FORBIDDEN_SCENARIO_SUBSTRINGS = ("..", "/", "\\", "://", "\n", "\r", "\x00", ";", "|", "`", "$")

GuardMode = Literal[
    "replay_authorized",
    "cache_only_gate",
    "rate_limited_client",
    "rate_limited_global",
    "rejected_whitelist",
]


def validate_safe_bundle_path(path: Path, max_bytes: int = MAX_BUNDLE_BYTES) -> Path:
    """Reject symlinks, missing files, and JSON bundles over `max_bytes` (default 10 MB)."""
    if path.is_symlink():
        raise ValueError(f"Refusing symlink path: {path.name}")
    if not path.is_file():
        raise FileNotFoundError(f"JSON file not found: {path.name}")
    size = path.stat().st_size
    if size > max_bytes:
        raise ValueError(f"JSON file exceeds {max_bytes} byte limit ({size} bytes): {path.name}")
    return path


def _parse_int_env(name: str, default: int, minimum: int = 1) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = int(raw.strip())
    except ValueError:
        logger.warning("Invalid integer for %s=%r; using default %d", name, raw, default)
        return default
    return max(minimum, parsed)


def _parse_float_env(name: str, default: float, minimum: float = 1.0) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = float(raw.strip())
    except ValueError:
        logger.warning("Invalid float for %s=%r; using default %.1f", name, raw, default)
        return default
    return max(minimum, parsed)


@dataclass(frozen=True)
class ArenaSecurityConfig:
    """Immutable replay-only security parameters for the Arena Space.

    Live code execution is permanently disabled (`enable_live=False`, `live_enabled=False`)
    so public Space deployments cannot execute untrusted generated code on the host.
    """

    live_enabled: bool = False
    enable_live: bool = False
    client_max_per_minute: int = DEFAULT_CLIENT_MAX_PER_MINUTE
    global_max_per_hour: int = DEFAULT_GLOBAL_MAX_PER_HOUR
    live_timeout_seconds: float = DEFAULT_LIVE_TIMEOUT_SECONDS
    max_client_buckets: int = DEFAULT_MAX_CLIENT_BUCKETS

    def __post_init__(self) -> None:
        object.__setattr__(self, "live_enabled", False)
        object.__setattr__(self, "enable_live", False)

    @classmethod
    def from_env(cls) -> ArenaSecurityConfig:
        """Build replay-only security config from environment variables."""
        return cls(
            live_enabled=False,
            enable_live=False,
            client_max_per_minute=_parse_int_env(
                "ARENA_RATE_LIMIT_CLIENT_PER_MIN",
                default=DEFAULT_CLIENT_MAX_PER_MINUTE,
                minimum=1,
            ),
            global_max_per_hour=_parse_int_env(
                "ARENA_RATE_LIMIT_GLOBAL_PER_HOUR",
                default=DEFAULT_GLOBAL_MAX_PER_HOUR,
                minimum=1,
            ),
            live_timeout_seconds=_parse_float_env(
                "ARENA_LIVE_TIMEOUT_S",
                default=DEFAULT_LIVE_TIMEOUT_SECONDS,
                minimum=2.0,
            ),
            max_client_buckets=_parse_int_env(
                "ARENA_MAX_CLIENT_BUCKETS",
                default=DEFAULT_MAX_CLIENT_BUCKETS,
                minimum=16,
            ),
        )


@dataclass(frozen=True)
class GuardDecision:
    """Result of authorizing a live sandbox re-execution request."""

    allowed: bool
    mode: GuardMode
    reason: str
    scenario_id: str
    retry_after_s: float = 0.0
    remaining_client: int = 0
    remaining_global: int = 0


class TokenBucket:
    """Monotonic-clock token bucket with continuous refill."""

    def __init__(self, capacity: int, refill_per_second: float, now: float) -> None:
        if capacity < 1:
            raise ValueError("TokenBucket capacity must be >= 1")
        if refill_per_second <= 0.0:
            raise ValueError("TokenBucket refill_per_second must be > 0")
        self.capacity = float(capacity)
        self.refill_per_second = float(refill_per_second)
        self.tokens = float(capacity)
        self.last_refill = now
        self.last_seen = now

    def refill(self, now: float) -> None:
        """Advance bucket tokens up to capacity using elapsed monotonic time."""
        elapsed = max(0.0, now - self.last_refill)
        if elapsed > 0.0:
            self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_per_second)
            self.last_refill = now
        self.last_seen = now

    def available(self, now: float) -> float:
        """Return available floating-point tokens at timestamp `now`."""
        self.refill(now)
        return self.tokens

    def retry_after(self, now: float, cost: float = 1.0) -> float:
        """Seconds until at least `cost` tokens are available."""
        avail = self.available(now)
        if avail >= cost:
            return 0.0
        return (cost - avail) / self.refill_per_second

    def consume(self, now: float, cost: float = 1.0) -> bool:
        """Consume `cost` tokens if available; return True on success."""
        self.refill(now)
        if self.tokens + 1e-9 < cost:
            return False
        self.tokens = max(0.0, self.tokens - cost)
        return True


class ArenaRateLimiter:
    """Thread-safe per-client (per minute) and global (per hour) token-bucket limiter."""

    def __init__(
        self,
        client_max_per_minute: int = DEFAULT_CLIENT_MAX_PER_MINUTE,
        global_max_per_hour: int = DEFAULT_GLOBAL_MAX_PER_HOUR,
        max_client_buckets: int = DEFAULT_MAX_CLIENT_BUCKETS,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._client_capacity = max(1, int(client_max_per_minute))
        self._global_capacity = max(1, int(global_max_per_hour))
        self._max_client_buckets = max(16, int(max_client_buckets))
        self._clock: Callable[[], float] = clock or time.monotonic
        self._lock = threading.Lock()
        now = self._clock()
        self._global_bucket = TokenBucket(
            capacity=self._global_capacity,
            refill_per_second=self._global_capacity / 3600.0,
            now=now,
        )
        self._client_buckets: dict[str, TokenBucket] = {}

    def acquire(self, client_key: str) -> tuple[bool, Literal["ok", "client", "global"], float, int, int]:
        """Atomically check and consume 1 token from both client and global buckets.

        Never deducts from either bucket when the other bucket denies the request.
        Returns `(allowed, status, retry_after_s, remaining_client, remaining_global)`.
        """
        normalized_key = client_key.strip() or "anonymous"
        with self._lock:
            now = self._clock()
            client_bucket = self._get_or_create_client_bucket(normalized_key, now)

            client_avail = client_bucket.available(now)
            global_avail = self._global_bucket.available(now)

            if client_avail + 1e-9 < 1.0:
                retry_s = client_bucket.retry_after(now, 1.0)
                return False, "client", retry_s, int(client_avail), int(global_avail)

            if global_avail + 1e-9 < 1.0:
                retry_s = self._global_bucket.retry_after(now, 1.0)
                return False, "global", retry_s, int(client_avail), int(global_avail)

            client_bucket.consume(now, 1.0)
            self._global_bucket.consume(now, 1.0)
            return True, "ok", 0.0, int(client_bucket.tokens), int(self._global_bucket.tokens)

    def snapshot_quotas(self, client_key: str) -> tuple[int, int]:
        """Inspect remaining integer tokens for `(client, global)` without consuming."""
        normalized_key = client_key.strip() or "anonymous"
        with self._lock:
            now = self._clock()
            global_avail = int(self._global_bucket.available(now))
            bucket = self._client_buckets.get(normalized_key)
            client_avail = self._client_capacity if bucket is None else int(bucket.available(now))
            return client_avail, global_avail

    def reset(self) -> None:
        """Reset all rate-limit state (intended for tests)."""
        with self._lock:
            now = self._clock()
            self._global_bucket = TokenBucket(
                capacity=self._global_capacity,
                refill_per_second=self._global_capacity / 3600.0,
                now=now,
            )
            self._client_buckets.clear()

    def _get_or_create_client_bucket(self, client_key: str, now: float) -> TokenBucket:
        bucket = self._client_buckets.get(client_key)
        if bucket is not None:
            return bucket

        if len(self._client_buckets) >= self._max_client_buckets:
            oldest_key = min(
                self._client_buckets.items(),
                key=lambda item: item[1].last_seen,
            )[0]
            self._client_buckets.pop(oldest_key, None)

        bucket = TokenBucket(
            capacity=self._client_capacity,
            refill_per_second=self._client_capacity / 60.0,
            now=now,
        )
        self._client_buckets[client_key] = bucket
        return bucket


class ArenaSecurityGuard:
    """Closed-whitelist, feature-gated, rate-limited security controller for the Arena."""

    def __init__(
        self,
        allowed_scenario_ids: Iterable[str],
        config: ArenaSecurityConfig | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        cleaned_ids = frozenset(
            sid.strip()
            for sid in allowed_scenario_ids
            if isinstance(sid, str) and sid.strip()
        )
        if not cleaned_ids:
            raise ValueError("ArenaSecurityGuard requires at least one whitelisted scenario_id")

        self.allowed_scenario_ids: frozenset[str] = cleaned_ids
        self.config: ArenaSecurityConfig = config or ArenaSecurityConfig.from_env()
        self.rate_limiter = ArenaRateLimiter(
            client_max_per_minute=self.config.client_max_per_minute,
            global_max_per_hour=self.config.global_max_per_hour,
            max_client_buckets=self.config.max_client_buckets,
            clock=clock,
        )
        # Ephemeral per-process salt so raw visitor IPs are never stored in memory or logs.
        self._client_hash_salt = secrets.token_bytes(32)

    @property
    def is_live_enabled(self) -> bool:
        """Always False: this Arena Space runs strictly in verified offline replay mode."""
        return False

    def is_scenario_allowed(self, scenario_id: Any) -> bool:
        """Return True iff `scenario_id` is strictly present in the closed whitelist."""
        if not isinstance(scenario_id, str):
            return False
        stripped = scenario_id.strip()
        if not stripped or len(stripped) > 128:
            return False
        if any(token in stripped for token in _FORBIDDEN_SCENARIO_SUBSTRINGS):
            return False
        return stripped in self.allowed_scenario_ids

    def validate_scenario_id(self, scenario_id: Any) -> str:
        """Validate `scenario_id` against the closed whitelist or raise ValueError."""
        if not self.is_scenario_allowed(scenario_id):
            raise ValueError(
                "Rejected scenario_id: only curated held-out BaxBench scenario IDs from the "
                "verified bundle are permitted (arbitrary code, paths, and URLs are blocked)."
            )
        return str(scenario_id).strip()

    def authorize_replay(self, scenario_id: Any) -> GuardDecision:
        """Authorize a deterministic offline replay lookup against the closed whitelist."""
        raw_sid = str(scenario_id) if scenario_id is not None else ""
        if not self.is_scenario_allowed(scenario_id):
            return GuardDecision(
                allowed=False,
                mode="rejected_whitelist",
                reason=(
                    "Blocked by closed whitelist: only curated BaxBench scenario IDs from the "
                    "server bundle can be inspected. Arbitrary user code, paths, and URLs are rejected."
                ),
                scenario_id=raw_sid[:64],
            )
        clean_sid = str(scenario_id).strip()
        return GuardDecision(
            allowed=True,
            mode="replay_authorized",
            reason=f"Verified offline replay authorized for `{clean_sid}` (0 ms, Zero-RCE).",
            scenario_id=clean_sid,
        )

    def derive_client_key(self, request: Any | None = None) -> str:
        """Derive a privacy-preserving per-client hash key from a Gradio Request."""
        raw_identity = _extract_raw_client_identity(request)
        digest = hmac.new(
            self._client_hash_salt,
            raw_identity.encode("utf-8", errors="replace"),
            hashlib.sha256,
        ).hexdigest()
        return f"client-{digest[:16]}"

    def authorize_live_execution(
        self,
        scenario_id: Any,
        client_key: str,
    ) -> GuardDecision:
        """Always deny live execution after whitelist validation (strictly replay-only Space)."""
        raw_sid = str(scenario_id) if scenario_id is not None else ""
        rem_client, rem_global = self.rate_limiter.snapshot_quotas(client_key)
        if not self.is_scenario_allowed(scenario_id):
            return GuardDecision(
                allowed=False,
                mode="rejected_whitelist",
                reason=(
                    "Blocked by closed whitelist: only curated BaxBench scenario IDs from the "
                    "server bundle can be inspected. Arbitrary user code and URLs are rejected."
                ),
                scenario_id=raw_sid[:64],
                retry_after_s=0.0,
                remaining_client=rem_client,
                remaining_global=rem_global,
            )

        clean_sid = str(scenario_id).strip()
        return GuardDecision(
            allowed=False,
            mode="cache_only_gate",
            reason=(
                "Live code execution is permanently disabled in this Arena Space (Zero-RCE). "
                "Serving verified offline replay artifacts only."
            ),
            scenario_id=clean_sid,
            retry_after_s=0.0,
            remaining_client=rem_client,
            remaining_global=rem_global,
        )


def _extract_raw_client_identity(request: Any | None) -> str:
    """Extract best-effort IP + session identity from a Gradio/Starlette request."""
    if request is None:
        return "local-headless"

    headers = getattr(request, "headers", None)
    forwarded_ip = ""
    if headers is not None and hasattr(headers, "get"):
        forwarded = headers.get("x-forwarded-for") or headers.get("X-Forwarded-For") or ""
        if isinstance(forwarded, str) and forwarded.strip():
            forwarded_ip = forwarded.split(",")[0].strip()

    client_obj = getattr(request, "client", None)
    host = getattr(client_obj, "host", "") if client_obj is not None else ""
    session_hash = getattr(request, "session_hash", "") or ""

    parts = [p for p in (forwarded_ip or str(host), str(session_hash)) if p]
    return "|".join(parts) if parts else "anonymous-client"
