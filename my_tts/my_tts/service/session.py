"""Two-stage streaming pipeline for the WebSocket service.

Concurrency model
-----------------
Per utterance::

    text --> splitter --> unit --> acoustic stage --> mel chunks
                                                       |
                                          bounded buffer (4 chunks)
                                                       v
                          PCM frames <-- vocoder stage <-- mel chunk

The acoustic stage (frontend + FastSpeech2) and the vocoder stage (HiFi-GAN)
run in separate worker slots and therefore overlap in time.  They use
**different** pipeline instances, because a streaming vocoder owns mutable
overlap buffers; every pooled pipeline still shares the same checkpoint weights.

Control objects are created on the event-loop thread.  ``run`` is blocking and
must be placed on a dedicated executor thread by the endpoint, which then only
drains an ``asyncio.Queue`` of :class:`AudioChunk` values.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from my_tts.interfaces import AudioChunk, FloatArray
from my_tts.models.streaming_vocoder import blend_overlap
from my_tts.pipeline import TTSPipeline
from my_tts.utils.audio import float_to_pcm16, validate_waveform
from my_tts.utils.timing import LatencyTracker

LOGGER = logging.getLogger("my_tts.service")

# Bounds memory and turns a slow client into acoustic backpressure instead of
# unbounded growth.  Four chunks is a few hundred milliseconds of audio.
STAGE_BUFFER_SIZE = 4

StageRole = Literal["acoustic", "vocoder"]


class ServiceBusy(RuntimeError):
    """Raised when no worker slot is available; surfaced as a client error."""


@dataclass(slots=True)
class SynthesisStats:
    """Measured latency data; never asserted against a target by the server."""

    created_at: float = field(default_factory=time.perf_counter)
    first_packet_ms: float | None = None
    completed_ms: float | None = None
    chunk_count: int = 0
    cancelled: bool = False
    error: str | None = None

    def to_dict(self) -> dict[str, float | int | bool | str | None]:
        return {
            "first_packet_ms": self.first_packet_ms,
            "completed_ms": self.completed_ms,
            "chunk_count": self.chunk_count,
            "cancelled": self.cancelled,
            "error": self.error,
        }


@dataclass(frozen=True, slots=True)
class SessionOptions:
    queue_maxsize: int = 4
    session_timeout_seconds: float = 60.0
    cancel_check_interval_s: float = 0.05
    # Real mel slicing configuration reported in the handshake and used by the
    # vocoder stage; the client queue size is a separate transport concern.
    chunk_frames: int = 20
    overlap_frames: int = 4
    prebuffer_chunks: int = 2

    def __post_init__(self) -> None:
        if self.queue_maxsize <= 0:
            raise ValueError("queue_maxsize must be positive.")
        if self.session_timeout_seconds <= 0:
            raise ValueError("session_timeout_seconds must be positive.")
        if self.cancel_check_interval_s <= 0:
            raise ValueError("cancel_check_interval_s must be positive.")
        if self.chunk_frames <= 0:
            raise ValueError("chunk_frames must be positive.")
        if not 0 <= self.overlap_frames < self.chunk_frames:
            raise ValueError("overlap_frames must be in [0, chunk_frames).")
        if self.prebuffer_chunks <= 0:
            raise ValueError("prebuffer_chunks must be positive.")


class _PipelinePool:
    """Borrow/return pool whose semaphore enforces the non-blocking slot limit."""

    def __init__(self, pipelines: list[TTSPipeline], executor: ThreadPoolExecutor) -> None:
        if not pipelines:
            raise ValueError("A worker pool requires at least one pipeline.")
        self._pipelines = deque(pipelines)
        self._slots = threading.BoundedSemaphore(len(pipelines))
        self._executor = executor

    def submit(
        self,
        function: Callable[[TTSPipeline], None],
        role: StageRole,
    ) -> Future[None]:
        if not self._slots.acquire(blocking=False):
            raise ServiceBusy(f"All {role} workers are busy; retry shortly.")
        try:
            pipeline = self._pipelines.popleft()
        except IndexError:  # pragma: no cover - internal invariant guard
            self._slots.release()
            raise ServiceBusy(f"{role} pipeline pool is exhausted.") from None

        def run() -> Any:
            try:
                return function(pipeline)
            finally:
                self._pipelines.append(pipeline)
                self._slots.release()

        return self._executor.submit(run)


class ServicePipelines:
    """Worker pools and pipelines shared by every WebSocket connection."""

    def __init__(
        self,
        pipeline_factory: Callable[[], TTSPipeline],
        *,
        acoustic_workers: int = 2,
        vocoder_workers: int = 2,
        max_pending_requests: int = 64,
    ) -> None:
        if acoustic_workers <= 0 or vocoder_workers <= 0 or max_pending_requests <= 0:
            raise ValueError("Worker counts and request limit must be positive.")
        self._executor = ThreadPoolExecutor(
            max_workers=acoustic_workers + vocoder_workers,
            thread_name_prefix="tts-worker",
        )
        acoustic_pipelines = [pipeline_factory() for _ in range(acoustic_workers)]
        vocoder_pipelines = [pipeline_factory() for _ in range(vocoder_workers)]
        self._acoustic = _PipelinePool(acoustic_pipelines, self._executor)
        self._vocoder = _PipelinePool(vocoder_pipelines, self._executor)
        self._request_pool = ThreadPoolExecutor(
            max_workers=max_pending_requests,
            thread_name_prefix="tts-request",
        )
        self._reference = acoustic_pipelines[0]
        self._max_pending_requests = max_pending_requests
        self._pending = threading.BoundedSemaphore(max_pending_requests)
        self._closed = False

    @property
    def sample_rate(self) -> int:
        return self._reference.sample_rate

    @property
    def reference(self) -> TTSPipeline:
        """Pipeline reserved for read-only splitting and handshake inspection."""

        return self._reference

    @property
    def max_pending_requests(self) -> int:
        return self._max_pending_requests

    def submit(self, stage: Callable[[TTSPipeline], None], role: StageRole) -> Future[None]:
        pool = self._acoustic if role == "acoustic" else self._vocoder
        return pool.submit(stage, role)

    @property
    def request_executor(self) -> ThreadPoolExecutor:
        """Executor for blocking session runs; the ASGI loop must not join them."""

        return self._request_pool

    def reserve_request_slot(self) -> bool:
        return self._pending.acquire(blocking=False)

    def release_request(self) -> None:
        self._pending.release()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._executor.shutdown(wait=False, cancel_futures=True)
        self._request_pool.shutdown(wait=False, cancel_futures=True)


class StreamingSession:
    """Owns the stage buffer and publish path for one utterance.

    The event loop is captured at construction.  Both worker tasks only touch it
    through ``call_soon_threadsafe``, which is the only thread-safe way to put an
    item into an ``asyncio.Queue`` owned by that loop.
    """

    def __init__(
        self,
        services: ServicePipelines,
        text: str,
        *,
        loop: asyncio.AbstractEventLoop,
        queue: asyncio.Queue,
        stats: SynthesisStats,
        request_id: str,
        chunk_frames: int = 20,
        overlap_frames: int = 0,
    ) -> None:
        if chunk_frames <= 0:
            raise ValueError("chunk_frames must be positive.")
        if not 0 <= overlap_frames < chunk_frames:
            raise ValueError("overlap_frames must be in [0, chunk_frames).")
        self.services = services
        self.text = text
        self.loop = loop
        self.queue = queue
        self.stats = stats
        self.request_id = request_id
        self.chunk_frames = chunk_frames
        self.overlap_frames = overlap_frames
        self._buffer: deque[FloatArray] = deque()
        self._condition = threading.Condition()
        self._acoustic_done = False
        self._cancel = threading.Event()
        self._terminal_published = False
        # Set by the transport callback whenever an item finally leaves the
        # client queue; blocked workers wait on it instead of dropping audio.
        self._queue_space = asyncio.Event()
        self._queue_space.set()
        self.finished = threading.Event()

    @property
    def queue_space(self) -> asyncio.Event:
        """Event the transport sets after consuming an item from ``queue``."""

        return self._queue_space

    def notify_queue_progress(self) -> None:
        """Wake a worker waiting for client-queue space (event-loop thread)."""

        self._queue_space.set()

    def _mark_queue_full(self) -> None:
        """Loop-side: the queue is full, so workers must wait before retrying."""

        self._queue_space.clear()

    def cancel(self) -> None:
        self._cancel.set()
        with self._condition:
            self._buffer.clear()
            self._condition.notify_all()
        # Unblock any worker parked on the client-queue event.
        try:
            self.loop.call_soon_threadsafe(self._queue_space.set)
        except RuntimeError:  # pragma: no cover - loop already closed
            self._queue_space.set()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    def run(self) -> None:
        """Execute both stages; blocking call for an executor thread.

        The request permit acquired by ``ServicePipelines.submit_request`` is
        released here so it is held for exactly the lifetime of one utterance.
        """

        tracker = LatencyTracker()
        acoustic: Future[None] | None = None
        vocoder: Future[None] | None = None
        try:
            units = list(self.services.reference.iter_units(self.text))
            if not units:
                # Reported to the client in the ``end`` message.  A silent
                # terminal frame alone would be indistinguishable from a
                # successful utterance of zero duration.
                self.stats.error = "No speakable text."
                return

            # Both slots must be acquired before either stage starts.  Without a
            # vocoder consumer the acoustic stage would fill the bounded buffer
            # and wait forever while holding its worker, so a partial acquisition
            # is rolled back instead of leaving an orphaned producer.
            try:
                acoustic = self.services.submit(
                    lambda pipeline: self._acoustic_stage(pipeline, units, tracker),
                    "acoustic",
                )
            except ServiceBusy as error:
                self.stats.error = str(error)
                raise
            try:
                vocoder = self.services.submit(
                    lambda pipeline: self._vocoder_stage(pipeline, tracker),
                    "vocoder",
                )
            except ServiceBusy as error:
                self.stats.error = str(error)
                self._rollback(acoustic)
                raise
            acoustic.add_done_callback(self._log_stage_failure("acoustic"))
            vocoder.add_done_callback(self._log_stage_failure("vocoder"))
            # A failure in either stage must stop its peer: if the vocoder dies,
            # the acoustic stage would otherwise block on a full buffer forever.
            try:
                acoustic.result()
                vocoder.result()
            except Exception:
                self.cancel()
                for future in (acoustic, vocoder):
                    future.cancel()
                raise
        except Exception as error:
            if not self.stats.error:
                self.stats.error = f"{type(error).__name__}: {error}"
            LOGGER.exception("Request %s failed", self.request_id)
        finally:
            self.stats.completed_ms = tracker.elapsed_ms
            self.stats.cancelled = self.cancelled
            self.services.release_request()
            self._publish_terminal()
            self.finished.set()

    def _rollback(self, future: Future[None]) -> None:
        """Cancel a stage that already started and wait for its worker slot.

        ``Future.cancel`` only works before a task starts running.  A running
        stage must observe cancellation and be unblocked from the condition
        variable, otherwise it would keep the pipeline (and its process slot)
        forever even though the request already returned an error.
        """

        self._cancel.set()
        with self._condition:
            self._condition.notify_all()
        future.cancel()
        # Bounded wait: a stage that ignores cancellation must not hang the
        # request thread.  The worker still releases its slot when it returns.
        try:
            future.result(timeout=5.0)
        except (concurrent.futures.CancelledError, TimeoutError):
            pass
        except Exception:  # pragma: no cover - the failure was the reason to roll back
            pass

    def _acoustic_stage(
        self,
        pipeline: TTSPipeline,
        units: list[tuple[int, str]],
        tracker: LatencyTracker,
    ) -> None:
        context = pipeline.worker_context()
        try:
            for _, unit in units:
                if self.cancelled:
                    return
                with tracker.measure("acoustic.total_ms"):
                    mel = context.encode_unit(unit)
                with self._condition:
                    # Bounded buffer is correct here: the producer outruns the
                    # vocoder for the same unit, and the timeout re-checks
                    # cancellation so a dead vocoder cannot strand this worker.
                    while len(self._buffer) >= STAGE_BUFFER_SIZE and not self.cancelled:
                        self._condition.wait(timeout=0.05)
                    if self.cancelled:
                        return
                    self._buffer.append(mel)
                    self._condition.notify_all()
        finally:
            with self._condition:
                self._acoustic_done = True
                self._condition.notify_all()

    def _vocoder_stage(self, pipeline: TTSPipeline, tracker: LatencyTracker) -> None:
        # The pool already owns this pipeline for the whole stage; its vocoder is
        # the only consumer of the buffer.  Each unit is vocoded as successives
        # mel-frame blocks of ``chunk_frames`` (sharing ``overlap_frames``) so a
        # long sentence starts streaming audio long before its mel is finished
        # being vocoded, and so a chunk can be flushed to the client immediately.
        context = pipeline.worker_context()
        sequence = 0
        try:
            while True:
                with self._condition:
                    while (
                        not self._buffer
                        and not self._acoustic_done
                        and not self.cancelled
                    ):
                        self._condition.wait(timeout=0.05)
                    if self.cancelled or not self._buffer:
                        return
                    mel = self._buffer.popleft()
                    self._condition.notify_all()

                for pcm in self._vocode_unit(context, mel, tracker):
                    if self.cancelled:
                        return
                    self._deliver(
                        AudioChunk(
                            seq=sequence,
                            is_final=False,
                            pcm=pcm,
                            sample_rate=pipeline.sample_rate,
                            timings={"request_ms": tracker.elapsed_ms},
                        )
                    )
                    sequence += 1
                    self.stats.chunk_count = sequence
        finally:
            context.reset()

    def _vocode_unit(
        self,
        context,
        mel: FloatArray,
        tracker: LatencyTracker,
    ) -> Iterator[bytes]:
        """Vocode one unit as overlapping mel blocks, yielding PCM per block.

        Block boundaries share ``overlap_frames`` frames so the seam is blended
        rather than concatenated.  Total emitted samples equal ``frames *
        hop_length`` exactly: ``WorkerContext.iter_pcm_chunks`` removes the
        duplicated region once instead of concatenating it twice, so audio can
        leave the worker before the whole unit has been vocoded.
        """

        with tracker.measure("vocoder.total_ms"):
            for block in context.iter_pcm_chunks(mel):
                if self.cancelled:
                    return
                if block.size:
                    yield float_to_pcm16(block)

    def _deliver(self, chunk: AudioChunk) -> None:
        """Publish one chunk, blocking the worker while the client queue is full.

        Dropping audio would make the sequence numbers non-contiguous and cut
        audible segments out of the stream mid-sentence.  A bounded queue plus a
        blocking producer is real backpressure: a slow client stalls the vocoder
        instead of losing samples.
        """

        while not self.cancelled:
            # ``asyncio.Queue`` guards its state with a threading lock, so a
            # bounded ``put_nowait`` is safe from this worker thread.  A full
            # queue is waited on until the transport pumps an item out.
            try:
                self.queue.put_nowait(chunk)
                return
            except asyncio.QueueFull:
                self.loop.call_soon_threadsafe(self._mark_queue_full)
            # Wait for transport progress without blocking the event loop.
            try:
                asyncio.run_coroutine_threadsafe(
                    self._queue_space.wait(), self.loop
                ).result(timeout=5.0)
            except (TimeoutError, concurrent.futures.TimeoutError):
                # A client that never consumes must not pin the worker forever;
                # session timeout still applies, so keep retrying until cancelled.
                continue

    def _publish_terminal(self) -> None:
        """Publish exactly one empty terminal chunk regardless of outcome."""

        if self._terminal_published:
            return
        self._terminal_published = True
        terminal = AudioChunk(
            seq=self.stats.chunk_count,
            is_final=True,
            pcm=b"",
            sample_rate=self.services.sample_rate,
            timings={},
        )
        # Never evict an audio chunk to make room: that would cut audible audio
        # and break the terminal sequence number.  Wait for real queue space, the
        # same backpressure contract the audio chunks use.
        while True:
            try:
                self.queue.put_nowait(terminal)
                return
            except asyncio.QueueFull:
                pass
            try:
                asyncio.run_coroutine_threadsafe(
                    self._queue_space.wait(), self.loop
                ).result(timeout=5.0)
            except (TimeoutError, concurrent.futures.TimeoutError):
                continue
            except RuntimeError:  # pragma: no cover - loop already closed
                return

    def _log_stage_failure(self, role: str):
        def callback(future: Future) -> None:
            error = future.exception()
            if error is not None:
                LOGGER.error(
                    "%s stage failed for %s: %s",
                    role,
                    self.request_id,
                    error,
                )

        return callback
