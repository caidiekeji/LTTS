"""FastAPI WebSocket streaming TTS endpoint."""

from __future__ import annotations

import asyncio
import itertools
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState

from my_tts.interfaces import AudioChunk
from my_tts.models import StreamingHiFiGANVocoder
from my_tts.service.protocol import (
    AudioFrame,
    ProtocolError,
    decode_control,
    encode_control,
    handshake,
    parse_cancel,
    parse_request,
)
from my_tts.service.session import (
    ServicePipelines,
    SessionOptions,
    StreamingSession,
    SynthesisStats,
)

LOGGER = logging.getLogger("my_tts.service")


def create_app(
    services: ServicePipelines,
    options: SessionOptions | None = None,
) -> FastAPI:
    """Create the ASGI app around already-loaded pipelines.

    Model construction belongs to the caller because it needs a checkpoint and a
    device decision; this module never loads weights implicitly.
    """

    session_options = options or SessionOptions()
    reference_vocoder = services.reference.vocoder
    hop_length = (
        reference_vocoder.hop_length
        if isinstance(reference_vocoder, StreamingHiFiGANVocoder)
        else 1
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            # Inference threads are blocking; shut down outside the ASGI loop.
            await asyncio.to_thread(services.close)

    app = FastAPI(title="my_tts streaming service", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "sample_rate": services.sample_rate}

    @app.websocket("/tts/stream")
    async def stream_endpoint(websocket: WebSocket) -> None:
        await websocket.accept()
        await websocket.send_text(
            handshake(
                services.sample_rate,
                chunk_frames=session_options.chunk_frames,
                hop_length=hop_length,
                prebuffer_chunks=session_options.prebuffer_chunks,
            )
        )
        request_counter = itertools.count(1)

        while websocket.client_state == WebSocketState.CONNECTED:
            try:
                message = await websocket.receive()
            except WebSocketDisconnect:
                return
            if message.get("type") == "websocket.disconnect":
                return

            text_data = message.get("text")
            if text_data is None:
                await _safe_send_text(
                    websocket,
                    encode_control(
                        {
                            "type": "error",
                            "code": "binary_input",
                            "message": "Client input must be a JSON text message.",
                        }
                    ),
                )
                continue

            try:
                control = decode_control(text_data.encode("utf-8"))
                if control["type"] != "tts":
                    if control["type"] == "cancel":
                        parse_cancel(control)
                        await _safe_send_text(
                            websocket,
                            encode_control(
                                {
                                    "type": "error",
                                    "code": "no_active_request",
                                    "message": "Nothing to cancel.",
                                }
                            ),
                        )
                    else:
                        raise ProtocolError(
                            f"Unsupported control message: {control['type']!r}"
                        )
                    continue
                request_text = parse_request(control)
            except ProtocolError as error:
                await _safe_send_text(
                    websocket,
                    encode_control(
                        {"type": "error", "code": "bad_request", "message": str(error)}
                    ),
                )
                continue

            request_id = f"req-{next(request_counter)}"
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue = asyncio.Queue(maxsize=session_options.queue_maxsize)
            stats = SynthesisStats()
            session = StreamingSession(
                services,
                request_text,
                loop=loop,
                queue=queue,
                stats=stats,
                request_id=request_id,
                chunk_frames=session_options.chunk_frames,
                overlap_frames=session_options.overlap_frames,
            )
            if not services.reserve_request_slot():
                await _safe_send_text(
                    websocket,
                    encode_control(
                        {
                            "type": "error",
                            "code": "busy",
                            "message": "Server request limit reached; retry shortly.",
                        }
                    ),
                )
                continue
            try:
                # ``run`` blocks on worker threads and must never run on the ASGI
                # loop; after this point the permit belongs to the session.
                loop.run_in_executor(services.request_executor, session.run)
            except RuntimeError:
                services.release_request()
                await _safe_send_text(
                    websocket,
                    encode_control(
                        {
                            "type": "error",
                            "code": "busy",
                            "message": "Server is shutting down.",
                        }
                    ),
                )
                continue

            await _safe_send_text(
                websocket,
                encode_control({"type": "start", "request_id": request_id}),
            )
            started_at = time.perf_counter()
            await _pump_request(
                websocket,
                session,
                queue,
                stats,
                session_options,
                loop,
                started_at,
            )

    return app


async def _pump_request(
    websocket: WebSocket,
    session: StreamingSession,
    queue: asyncio.Queue,
    stats: SynthesisStats,
    options: SessionOptions,
    loop: asyncio.AbstractEventLoop,
    started_at: float,
) -> None:
    """Forward ordered chunks; handle cancel, timeout and disconnect.

    Only one ``receive`` task exists at a time.  When it fires, the queue wait is
    cancelled and recreated, so no message is consumed twice and no orphan task
    keeps polling a websocket that already returned a disconnect event.
    """

    deadline = loop.time() + options.session_timeout_seconds
    receive_task: asyncio.Task | None = None
    try:
        while True:
            if receive_task is None:
                receive_task = asyncio.create_task(websocket.receive())
            remaining = deadline - loop.time()
            if remaining <= 0:
                session.cancel()
                await _safe_send_text(
                    websocket,
                    encode_control(
                        {
                            "type": "error",
                            "code": "timeout",
                            "message": "Session timed out.",
                        }
                    ),
                )
                return

            queue_task = asyncio.create_task(queue.get())
            done, _ = await asyncio.wait(
                {queue_task, receive_task},
                timeout=min(remaining, options.cancel_check_interval_s),
                return_when=asyncio.FIRST_COMPLETED,
            )

            if receive_task in done:
                queue_task.cancel()
                try:
                    message = receive_task.result()
                except WebSocketDisconnect:
                    session.cancel()
                    return
                receive_task = None
                if message.get("type") == "websocket.disconnect":
                    session.cancel()
                    return
                text_data = message.get("text")
                if text_data is None:
                    continue
                try:
                    control = decode_control(text_data.encode("utf-8"))
                    if control["type"] != "cancel":
                        raise ProtocolError(
                            "Only 'cancel' is accepted while a request is active."
                        )
                    parse_cancel(control)
                except ProtocolError as error:
                    await _safe_send_text(
                        websocket,
                        encode_control(
                            {
                                "type": "error",
                                "code": "bad_request",
                                "message": str(error),
                            }
                        ),
                    )
                    continue
                session.cancel()
                stats.cancelled = True
                await _safe_send_text(
                    websocket,
                    encode_control(
                        {"type": "cancelled", "request_id": session.request_id}
                    ),
                )
                return

            if queue_task not in done:
                # No item arrived within the polling interval; nothing consumed a
                # slot, so do not announce queue progress.
                queue_task.cancel()
                continue

            chunk: AudioChunk = queue_task.result()
            # Freeing a queue slot is what resumes a worker blocked by
            # backpressure; the transport is the only consumer of this queue.
            session.notify_queue_progress()
            if stats.first_packet_ms is None:
                stats.first_packet_ms = (time.perf_counter() - started_at) * 1000.0
            if websocket.client_state != WebSocketState.CONNECTED:
                session.cancel()
                return
            await _safe_send_bytes(
                websocket,
                AudioFrame(
                    seq=chunk.seq,
                    is_final=chunk.is_final,
                    pcm=chunk.pcm,
                ).encode(),
            )
            if chunk.is_final:
                await _safe_send_text(
                    websocket,
                    encode_control({"type": "end", **stats.to_dict()}),
                )
                # Ensure all worker stages have stopped before the next request
                # starts, so a slow tail cannot outlive its pipeline slot.
                await asyncio.to_thread(session.finished.wait, options.session_timeout_seconds)
                return
    finally:
        if receive_task is not None:
            receive_task.cancel()


async def _safe_send_text(websocket: WebSocket, payload: str) -> None:
    if websocket.client_state == WebSocketState.CONNECTED:
        try:
            await websocket.send_text(payload)
        except (RuntimeError, WebSocketDisconnect):
            LOGGER.info("Client disconnected while sending a control message.")


async def _safe_send_bytes(websocket: WebSocket, payload: bytes) -> None:
    if websocket.client_state == WebSocketState.CONNECTED:
        try:
            await websocket.send_bytes(payload)
        except (RuntimeError, WebSocketDisconnect):
            LOGGER.info("Client disconnected while sending an audio frame.")
