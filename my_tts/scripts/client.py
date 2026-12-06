"""Command-line streaming client: play or record a sentence from the service."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

from my_tts.client.sinks import NullSink, SoundDeviceSink, WavFileSink
from my_tts.client.streaming import StreamResult, StreamingTTSClient


async def _run(args: argparse.Namespace) -> StreamResult:
    async with StreamingTTSClient(
        args.url,
        jitter_ms=args.jitter_ms,
        max_gap_wait_ms=args.max_gap_wait_ms,
        receive_timeout_s=args.timeout,
    ) as client:
        handshake = client.handshake
        assert handshake is not None
        logging.info(
            "connected: %d Hz, chunk=%.1f ms, prebuffer=%d chunks, protocol=%d",
            handshake.sample_rate,
            handshake.chunk_duration_ms,
            handshake.prebuffer_chunks,
            handshake.protocol_version,
        )
        if args.sink == "playback":
            sink = SoundDeviceSink(handshake.sample_rate, blocksize=args.blocksize)
        elif args.sink == "wav":
            sink = WavFileSink(args.output, handshake.sample_rate)
        else:
            sink = NullSink(handshake.sample_rate)
        try:
            return await client.synthesize(args.text, sink)
        finally:
            sink.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", type=str, help="Text to synthesize.")
    parser.add_argument(
        "--url", default="ws://127.0.0.1:8000/tts/stream", help="WebSocket endpoint."
    )
    parser.add_argument(
        "--sink",
        choices=("playback", "wav", "null"),
        default="playback",
        help="playback uses the sound device; wav writes a file; null only measures.",
    )
    parser.add_argument("--output", type=Path, default=Path("out.wav"))
    parser.add_argument("--jitter-ms", type=float, default=80.0)
    parser.add_argument("--max-gap-wait-ms", type=float, default=60.0)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--blocksize", type=int, default=512)
    parser.add_argument("--json", action="store_true", help="Print the report as JSON.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        result = asyncio.run(_run(args))
    except KeyboardInterrupt:
        return 130
    except (RuntimeError, ValueError, OSError) as error:
        logging.error("%s", error)
        return 1

    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(
            f"audio={result.audio_seconds:.3f}s "
            f"first_audio={_format_ms(result.first_audio_ms)} "
            f"total={_format_ms(result.completed_ms)} "
            f"rtf={result.realtime_factor:.3f} "
            f"underruns={result.underruns}"
        )
    return 0 if result.error is None else 2


def _format_ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}ms"


if __name__ == "__main__":
    sys.exit(main())
