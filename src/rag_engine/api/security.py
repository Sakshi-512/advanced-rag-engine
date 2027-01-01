import math
import secrets
import threading
import time
from collections import deque
from collections.abc import Callable

from pydantic import SecretStr


class SlidingWindowRateLimiter:
    """Allow each client a fixed number of requests in any rolling time window.

    State is kept in memory, so limits apply per process and reset on restart.
    """

    # Above this many tracked clients, idle ones are dropped to bound memory.
    _PRUNE_THRESHOLD = 10_000

    def __init__(
        self,
        max_requests: int,
        window_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_requests < 1:
            raise ValueError("max_requests must be at least 1")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")

        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._clock = clock
        self._requests: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, client_id: str) -> float | None:
        """Record a request, or return the seconds to wait if the limit is reached."""
        with self._lock:
            now = self._clock()
            window_start = now - self.window_seconds

            if len(self._requests) > self._PRUNE_THRESHOLD:
                self._prune(window_start)

            timestamps = self._requests.setdefault(client_id, deque())

            while timestamps and timestamps[0] <= window_start:
                timestamps.popleft()

            if len(timestamps) >= self.max_requests:
                return timestamps[0] - window_start

            timestamps.append(now)
            return None

    def _prune(self, window_start: float) -> None:
        idle = [
            key for key, times in self._requests.items() if not times or times[-1] <= window_start
        ]
        for key in idle:
            del self._requests[key]


def retry_after_header(wait_seconds: float) -> str:
    """Format a wait time for the Retry-After header, in whole seconds."""
    return str(max(1, math.ceil(wait_seconds)))


def is_valid_api_key(provided: str | None, expected: SecretStr) -> bool:
    """Compare a client's key with the configured key in constant time."""
    if not provided:
        return False

    return secrets.compare_digest(
        provided.encode("utf-8"),
        expected.get_secret_value().encode("utf-8"),
    )
