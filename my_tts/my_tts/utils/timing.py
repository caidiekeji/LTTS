"""Low-overhead latency instrumentation for synthesis pipelines."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from time import perf_counter
from types import MappingProxyType
from typing import Mapping


class LatencyTracker:
    """Accumulate named stage durations using a monotonic high-resolution clock.

    Values are expressed in milliseconds.  A tracker belongs to one request;
    sharing it between concurrent requests would make latency attribution
    ambiguous and is therefore intentionally outside this class's contract.
    """

    def __init__(self) -> None:
        self._started_at = perf_counter()
        self._durations: defaultdict[str, float] = defaultdict(float)

    @contextmanager
    def measure(self, stage: str) -> Iterator[None]:
        """Record a stage even when its implementation raises an exception."""

        started_at = perf_counter()
        try:
            yield
        finally:
            self._durations[stage] += (perf_counter() - started_at) * 1000.0

    def mark_once(self, name: str) -> None:
        """Record elapsed request time once, for example for first audio."""

        if name not in self._durations:
            self._durations[name] = self.elapsed_ms

    @property
    def elapsed_ms(self) -> float:
        return (perf_counter() - self._started_at) * 1000.0

    def snapshot(self) -> Mapping[str, float]:
        """Return an immutable view; later measurements cannot alter it."""

        return MappingProxyType(dict(sorted(self._durations.items())))
