"""
Security helpers for the ThermoCache API.

- Allowed CORS origins come from the ALLOWED_ORIGINS environment variable
  (comma-separated), defaulting to the local dashboard dev server.
- A small in-memory, per-IP sliding-window rate limiter for the
  expensive / state-changing endpoints. It is per-process only, so when
  running several workers or instances, put a shared limiter (e.g. at the
  reverse proxy) in front as well.
- Standard security response headers on every response.
"""

import os
import time
from collections import defaultdict, deque
from threading import Lock
from typing import Deque, Dict, List, Tuple

from fastapi import Request
from fastapi.responses import JSONResponse


DEFAULT_ALLOWED_ORIGINS = "http://localhost:3000,http://127.0.0.1:3000"


def get_allowed_origins() -> List[str]:
    """Return the list of origins allowed to call the API from a browser."""
    raw = os.getenv("ALLOWED_ORIGINS", DEFAULT_ALLOWED_ORIGINS)
    origins = [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]
    # Never allow a wildcard here; configure explicit origins instead.
    return [o for o in origins if o != "*"]


# path -> (max requests, window in seconds)
RATE_LIMITS: Dict[str, Tuple[int, int]] = {
    "/inference": (
        int(os.getenv("RATE_LIMIT_INFERENCE_PER_MIN", "60")),
        60,
    ),
    "/simulation/run": (
        int(os.getenv("RATE_LIMIT_SIMULATION_PER_MIN", "5")),
        60,
    ),
    "/simulate/tick": (
        int(os.getenv("RATE_LIMIT_TICK_PER_MIN", "120")),
        60,
    ),
}


class SlidingWindowRateLimiter:
    """Very small in-memory rate limiter keyed by (client, path)."""

    def __init__(self) -> None:
        self._hits: Dict[Tuple[str, str], Deque[float]] = defaultdict(deque)
        self._lock = Lock()

    def check(self, key: Tuple[str, str], limit: int, window: int) -> Tuple[bool, int]:
        """Record a hit. Returns (allowed, retry_after_seconds)."""
        now = time.monotonic()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] >= window:
                hits.popleft()
            if len(hits) >= limit:
                retry_after = int(window - (now - hits[0])) + 1
                return False, max(retry_after, 1)
            hits.append(now)
            # Keep memory bounded if many distinct clients show up.
            if len(self._hits) > 10_000:
                for k in [k for k, v in self._hits.items() if not v]:
                    del self._hits[k]
            return True, 0


rate_limiter = SlidingWindowRateLimiter()


def _client_id(request: Request) -> str:
    # Only trust X-Forwarded-For when explicitly running behind a proxy you control.
    if os.getenv("TRUST_PROXY_HEADERS", "false").lower() == "true":
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


async def rate_limit_middleware(request: Request, call_next):
    rule = RATE_LIMITS.get(request.url.path)
    if rule and request.method != "OPTIONS":
        limit, window = rule
        allowed, retry_after = rate_limiter.check(
            (_client_id(request), request.url.path), limit, window
        )
        if not allowed:
            return JSONResponse(
                status_code=429,
                content={"detail": "Too many requests. Please slow down."},
                headers={"Retry-After": str(retry_after)},
            )
    return await call_next(request)


SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Cross-Origin-Opener-Policy": "same-origin",
}

# The interactive docs (/docs, /redoc) load assets from a CDN, so the strict
# API CSP is only applied to the JSON endpoints.
API_CSP = "default-src 'none'; frame-ancestors 'none'"
DOCS_PATHS = ("/docs", "/redoc", "/openapi.json")


async def security_headers_middleware(request: Request, call_next):
    response = await call_next(request)
    for name, value in SECURITY_HEADERS.items():
        response.headers.setdefault(name, value)
    if not request.url.path.startswith(DOCS_PATHS):
        response.headers.setdefault("Content-Security-Policy", API_CSP)
    # Only meaningful over HTTPS; browsers ignore it on plain HTTP.
    if request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https":
        response.headers.setdefault(
            "Strict-Transport-Security", "max-age=63072000; includeSubDomains"
        )
    return response
