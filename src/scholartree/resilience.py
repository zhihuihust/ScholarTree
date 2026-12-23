"""Thread-safe circuit breaking for synchronous and asynchronous callers."""

import math
import random
import threading
import time
from collections.abc import Callable
from typing import Literal

_State = Literal["closed", "open", "half_open"]


class CircuitOpenError(RuntimeError):
    pass


class CircuitBreaker:
    def __init__(
        self,
        name: str,
        *,
        failure_threshold: int = 2,
        base_cooldown: float = 30.0,
        max_cooldown: float = 300.0,
        jitter_ratio: float = 0.1,
        clock: Callable[[], float] = time.monotonic,
        rand: Callable[[], float] = random.random,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be at least 1")
        if not 0 < base_cooldown <= max_cooldown or not math.isfinite(max_cooldown):
            raise ValueError("Expected finite cooldowns with 0 < base_cooldown <= max_cooldown")
        if not 0 <= jitter_ratio <= 1:
            raise ValueError("jitter_ratio must be between 0 and 1")
        self.name = name
        self._failure_threshold = failure_threshold
        self._base_cooldown = base_cooldown
        self._max_cooldown = max_cooldown
        self._jitter_ratio = jitter_ratio
        self._clock = clock
        self._rand = rand
        self._lock = threading.Lock()
        self.reset()

    @property
    def state(self) -> _State:
        with self._lock:
            if self._state == "open" and self._clock() >= self._open_until:
                return "half_open"
            return self._state

    def allow_request(self) -> bool:
        with self._lock:
            if self._state == "closed":
                return True
            if self._state == "open":
                if self._clock() < self._open_until:
                    return False
                self._state = "half_open"
            if self._probe_in_flight:
                return False
            self._probe_in_flight = True
            return True

    def release_probe(self) -> None:
        """Allow another probe after a cancellation or other neutral outcome."""
        with self._lock:
            if self._state == "half_open":
                self._probe_in_flight = False

    def record_success(self) -> None:
        self.reset()

    def record_failure(self) -> float:
        with self._lock:
            if self._state != "half_open":
                self._consecutive_failures += 1
                if self._consecutive_failures < self._failure_threshold:
                    return 0.0

            self._trip_count += 1
            try:
                delay = math.ldexp(self._base_cooldown, self._trip_count - 1)
            except OverflowError:  # A prolonged outage can exhaust the float exponent.
                delay = self._max_cooldown
            cooldown = min(self._max_cooldown, delay) * (1 + self._jitter_ratio * self._rand())
            self._state = "open"
            self._open_until = self._clock() + cooldown
            self._probe_in_flight = False
            return cooldown

    def reset(self) -> None:
        with self._lock:
            self._state: _State = "closed"
            self._consecutive_failures = 0
            self._trip_count = 0
            self._open_until = 0.0
            self._probe_in_flight = False
