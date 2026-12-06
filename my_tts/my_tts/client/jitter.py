"""Sequence-ordered jitter buffer for PCM16 streaming chunks.

Why a jitter buffer
-------------------
The server sends chunks in order over TCP, but a real playback client is not a
single loop: a transport task pushes packets, a playback thread pulls audio on a
fixed audio-clock schedule, and the audio device itself may ask for data on its
own callback thread.  Under that design, packets and playback progress
independently and a packet delivered a few milliseconds late must not be played
out of order, and a packet that never arrives must not stall the stream forever.

Rules implemented here
----------------------
* **Ordering.**  Playback only ever returns the packet whose sequence number is
  next.  Out-of-order packets wait in a sequence-ordered list.
* **Bounded wait.**  A gap causes ``wait_for_seq`` to wait at most
  ``max_wait_ms`` for the missing packet, then the gap is *skipped* and counted,
  so a lost packet degrades into a short silence instead of a hang.
* **Start prebuffer.**  Playback does not return audio before ``prebuffer``
  packets (or the stream end) are available, which absorbs startup jitter.
* **Sample alignment.**  A skipped packet's sample count is unknown to the
  receiver, so bytes are never fabricated.  ``PCM16Frame`` guarantees an even
  byte length, keeping every emitted block on a 16-bit sample boundary.
* **Duplicate rejection.**  A duplicated sequence number is dropped and counted;
  playing it twice would audibly repeat audio.

Thread-safety
-------------
``push`` is called from a transport task, ``pop``/``wait_for_seq``/``end_stream``
from the playback side.  Every mutation happens under one ``threading.Lock``;
waiters use the lock's condition variable, so a push wakes playback without a
busy loop.  ``JitterBuffer`` is deliberately not tied to an asyncio loop.
"""

from __future__ import annotations

import bisect
import threading
import time
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class PCM16Frame:
    """One decoded audio packet; byte length is always a whole sample count."""

    seq: int
    pcm: bytes

    def __post_init__(self) -> None:
        if self.seq < 0:
            raise ValueError("Frame sequence number must be non-negative.")
        if len(self.pcm) % 2:
            raise ValueError("PCM16 payload must have an even byte length.")

    @property
    def samples(self) -> int:
        return len(self.pcm) // 2


@dataclass(frozen=True, slots=True)
class JitterStats:
    """Accumulated buffer observability; cheap to expose in a client report."""

    received: int
    played: int
    duplicates: int
    late: int
    skipped: int
    max_reorder_lag: int
    max_fill: int

    @property
    def skipped_samples(self) -> int:
        # Skipped packets carry unknown lengths, so only the count is reported.
        return self.skipped


@dataclass(slots=True)
class _State:
    next_seq: int = 0
    started: bool = False
    ended: bool = False
    received: int = 0
    played: int = 0
    duplicates: int = 0
    late: int = 0
    skipped: int = 0
    max_reorder_lag: int = 0
    max_fill: int = 0
    pending: list[tuple[int, PCM16Frame]] = field(default_factory=list)


class JitterBuffer:
    """Order packets by sequence number and tolerate loss and reordering."""

    def __init__(
        self,
        *,
        prebuffer: int = 0,
        max_wait_ms: float = 60.0,
        max_fill: int = 512,
    ) -> None:
        if prebuffer < 0:
            raise ValueError("prebuffer cannot be negative.")
        if max_wait_ms < 0:
            raise ValueError("max_wait_ms cannot be negative.")
        if max_fill <= 0 or max_fill < prebuffer:
            raise ValueError("max_fill must be positive and at least the prebuffer.")
        self._prebuffer = prebuffer
        self._max_wait_s = max_wait_ms / 1000.0
        self._max_fill = max_fill
        self._condition = threading.Condition()
        self._state = _State()

    # ------------------------------------------------------------ properties
    @property
    def next_seq(self) -> int:
        with self._condition:
            return self._state.next_seq

    @property
    def pending(self) -> int:
        """Number of packets held out of order."""

        with self._condition:
            return len(self._state.pending)

    @property
    def ended(self) -> bool:
        with self._condition:
            return self._state.ended

    @property
    def started(self) -> bool:
        with self._condition:
            return self._state.started

    def stats(self) -> JitterStats:
        with self._condition:
            state = self._state
            return JitterStats(
                received=state.received,
                played=state.played,
                duplicates=state.duplicates,
                late=state.late,
                skipped=state.skipped,
                max_reorder_lag=state.max_reorder_lag,
                max_fill=state.max_fill,
            )

    # ---------------------------------------------------------------- writes
    def push(self, frame: PCM16Frame) -> bool:
        """Insert a packet; returns ``False`` when it is dropped as stale/duplicate.

        A packet older than ``next_seq`` was already played or skipped.  Playing
        it now would reorder audio, so it is discarded and reported, not queued.
        """

        with self._condition:
            state = self._state
            if state.ended:
                raise RuntimeError("Cannot push after the stream has ended.")
            if frame.seq < state.next_seq:
                state.late += 1
                return False
            if len(state.pending) >= self._max_fill:
                # The pending list only grows when playback stops consuming.  Draining the
                # oldest out-of-order packets would break ordering; refusing new
                # input makes the transport apply backpressure instead.
                raise BufferError(
                    f"Jitter buffer is full ({self._max_fill} packets); "
                    "playback is not consuming."
                )
            state.received += 1
            state.max_reorder_lag = max(
                state.max_reorder_lag, frame.seq - state.next_seq
            )
            bisect.insort(state.pending, (frame.seq, frame))
            self._drop_duplicates_locked()
            state.max_fill = max(state.max_fill, len(state.pending))
            self._condition.notify_all()
            return True

    def end_stream(self) -> None:
        """Mark the stream complete so waiters return instead of blocking."""

        with self._condition:
            self._state.ended = True
            self._condition.notify_all()

    # ---------------------------------------------------------------- reads
    def ready(self) -> bool:
        """Whether :meth:`pop` can return audio immediately (maybe empty)."""

        with self._condition:
            state = self._state
            if state.pending and state.pending[0][0] == state.next_seq:
                return True
            return state.ended

    def pop(self) -> PCM16Frame | None:
        """Return the next in-order packet, or ``None`` if none is ready.

        Missing packets are skipped here as well: the caller asked for "whatever
        is playable now", and holding the stream hostage to a lost packet is
        worse than a short silence.
        """

        with self._condition:
            state = self._state
            if not state.pending:
                if state.ended and not state.started:
                    state.started = True
                return None
            if not state.started:
                # Start-up waits for ``prebuffer`` packets, or for the stream to
                # end: an idle prebuffer would otherwise discard a fully received
                # but short utterance (one that never reached the threshold).
                if not state.ended and len(state.pending) < self._prebuffer:
                    return None
                state.started = True
            _discard_stale_locked(state)
            if not state.pending:
                return None
            seq, frame = state.pending[0]
            if seq != state.next_seq:
                # Only reachable when the stream ended with a hole; skip to it.
                state.skipped += seq - state.next_seq
                state.next_seq = seq
            state.pending.pop(0)
            state.next_seq = seq + 1
            state.played += 1
            self._condition.notify_all()
            return frame

    def wait_for_seq(self, timeout_s: float) -> PCM16Frame | None:
        """Block until the next packet arrives, ``timeout_s`` elapses, or a gap
        exceeds ``max_wait_ms`` after which the missing packets are skipped."""

        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive.")
        started_at = time.monotonic()
        with self._condition:
            state = self._state
            head_wait_started: float | None = None
            while True:
                frame = self.pop()
                if frame is not None:
                    return frame
                if not state.pending and state.ended:
                    return None
                now = time.monotonic()
                if now - started_at >= timeout_s:
                    return None
                if state.pending and state.pending[0][0] > state.next_seq:
                    # The head is ahead of the expected sequence: the packet(s)
                    # we are waiting for never arrived. Wait a bounded time for a
                    # late arrival, then jump the hole so playback continues.
                    if head_wait_started is None:
                        head_wait_started = now
                    if self._max_wait_s == 0 or now - head_wait_started >= self._max_wait_s:
                        state.skipped += state.pending[0][0] - state.next_seq
                        state.next_seq = state.pending[0][0]
                        head_wait_started = None
                        continue
                else:
                    # Still below the prebuffer threshold: keep waiting for more.
                    head_wait_started = None
                self._condition.wait(
                    timeout=max(0.0, min(timeout_s - (now - started_at), 0.05))
                )

    # -------------------------------------------------------------- internals
    def _drop_duplicates_locked(self) -> None:
        state = self._state
        unique: list[tuple[int, PCM16Frame]] = []
        seen: set[int] = set()
        for item in state.pending:
            if item[0] in seen:
                state.duplicates += 1
                continue
            seen.add(item[0])
            unique.append(item)
        state.pending = unique


def _discard_stale_locked(state: _State) -> None:
    """Remove packets that a previous gap-skip has already bypassed."""

    while state.pending and state.pending[0][0] < state.next_seq:
        state.pending.pop(0)


class FramePacer:
    """Maps buffer contents onto an audio clock for continuous playback.

    A real device consumes samples at ``sample_rate``.  :meth:`frames_due` says how
    many samples *should* have been written by a given instant, so the caller can
    top up its playback queue without either underflowing or building an
    unbounded device backlog.  It carries no audio and performs no I/O.
    """

    def __init__(self, sample_rate: int, *, prebuffer_seconds: float = 0.0) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive.")
        if prebuffer_seconds < 0:
            raise ValueError("prebuffer_seconds cannot be negative.")
        self._sample_rate = sample_rate
        self._prebuffer_seconds = prebuffer_seconds
        self._started_at: float | None = None
        self._written = 0

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    def start(self, now: float | None = None) -> None:
        """Start the audio clock; calling twice keeps the first start time."""

        if self._started_at is None:
            self._started_at = time.monotonic() if now is None else now

    @property
    def written(self) -> int:
        return self._written

    def frames_due(self, now: float | None = None) -> int:
        """Samples the device should already have consumed, minus what was written.

        A negative result means the caller is ahead of the clock (a device buffer
        is filling up), which is the normal steady state.
        """

        if self._started_at is None:
            return 0
        current = time.monotonic() if now is None else now
        elapsed = max(0.0, current - self._started_at - self._prebuffer_seconds)
        scheduled = int(elapsed * self._sample_rate)
        return scheduled - self._written

    def record(self, samples: int) -> None:
        if samples < 0:
            raise ValueError("Recorded sample count cannot be negative.")
        self._written += samples
