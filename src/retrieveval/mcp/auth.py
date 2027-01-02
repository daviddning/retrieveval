"""Bearer-key auth + per-key token-bucket rate limiting for the MCP server.

Full OAuth 2.1 is explicitly out of scope (documented in the README): the
server checks static bearer keys from RETRIEVEVAL_MCP_KEYS and enforces a
per-key token bucket. An empty bucket raises a tool error whose message
carries the 429 status and retry-after seconds.
"""

from __future__ import annotations

import time

from fastmcp.exceptions import ToolError
from fastmcp.server.auth import AccessToken, TokenVerifier


class StaticKeyVerifier(TokenVerifier):
    """Accept exactly the configured bearer keys; anything else is a 401."""

    def __init__(self, keys: dict[str, str], **kwargs):
        # keys: bearer token -> client id
        super().__init__(**kwargs)
        self.keys = keys

    async def verify_token(self, token: str) -> AccessToken | None:
        client_id = self.keys.get(token)
        if client_id is None:
            return None
        return AccessToken(token=token, client_id=client_id, scopes=[])


class TokenBucket:
    """`capacity` burst, refilling at `refill_per_sec` tokens per second."""

    def __init__(self, capacity: int, refill_per_sec: float, clock=time.monotonic):
        self.capacity = capacity
        self.refill = refill_per_sec
        self.clock = clock
        self._tokens = float(capacity)
        self._last = clock()

    def take(self) -> float | None:
        """Return None when allowed, else the seconds to wait (retry-after)."""
        now = self.clock()
        self._tokens = min(self.capacity, self._tokens + (now - self._last) * self.refill)
        self._last = now
        if self._tokens >= 1.0:
            self._tokens -= 1.0
            return None
        return (1.0 - self._tokens) / self.refill


class RateLimiter:
    """One bucket per client key (in-memory, single process)."""

    def __init__(
        self,
        capacity: int = 30,
        refill_per_sec: float = 1.0,
        clock=time.monotonic,
    ):
        self.capacity = capacity
        self.refill = refill_per_sec
        self.clock = clock
        self._buckets: dict[str, TokenBucket] = {}

    def check(self, key: str) -> None:
        """Raise a 429-shaped ToolError when the key's bucket is empty."""
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = TokenBucket(self.capacity, self.refill, clock=self.clock)
            self._buckets[key] = bucket
        wait = bucket.take()
        if wait is not None:
            raise ToolError(f"429 Too Many Requests: retry after {wait:.2f}s")
