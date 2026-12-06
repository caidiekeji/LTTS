"""Measure streaming latency end to end and report percentile statistics.

The benchmark runs the real server (uvicorn on loopback) and the real client, so
the numbers include JSON framing, WebSocket, chunk scheduling, jitter-buffer
start-up and the playback clock.  It reports, per request:

* ``first_packet_ms`` - first audio frame reached the *client* transport;
* ``first_audio_ms``  - first PCM block was handed to the sink (user-perceived);
* ``completed_ms``    - last block played out;
* ``rtf``             - client wall time / audio duration.

Note what ``rtf`` does *not* mean.  Playback is paced against an audio clock, so
a request can never finish sooner than its own duration: for a client whose
synthesiser keeps up, ``rtf`` converges to 1.0 and values below 1 are not
reachable by design.  That makes it a real-time *headroom* signal (``> 1`` means
the stream fell behind and the sink starved), not a measure of model throughput.
Throughput is measured server-side: ``samples`` holds each request's
``server.completed_ms``, which excludes playback pacing.

Percentiles are reported, not just the mean: a p95 regression is what users
notice, and an average hides it.  No threshold is asserted here - a benchmark
that fails itself on a busy CI machine teaches people to ignore it.  Pass
``--max-first-audio-ms`` to enforce a target explicitly.

Without ``--fake`` the benchmark needs the same three artefacts as the service.
The audio section of the configuration must describe the checkpoints, and a
mismatch there changes every number below it (a wrong hop length alone rescales
RTF by the ratio), so ``--derive-config`` reads it from the checkpoints instead
of trusting a hand-written file.  The resolved values are recorded in the report
either way, so a measurement can always be traced back to the weights that
produced it.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import socket
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import yaml

LOGGER = logging.getLogger("my_tts.benchmark")

# The package's own defaults, used as the base when the audio section has to be
# derived from checkpoints rather than read from a deployment file.
_PACKAGE_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"

DEFAULT_TEXT = (
    "今天天气很好，我们来测试流式语音合成的首包延迟。"
    "This sentence checks that the English half also streams without a gap."
)


def percentile(values: list[float], fraction: float) -> float:
    """Linear-interpolation percentile (the ``numpy`` default convention).

    Implemented locally so the benchmark does not require NumPy: it must also be
    usable from a bare client environment.
    """

    if not values:
        raise ValueError("Cannot take a percentile of an empty sample.")
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be in [0, 1].")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def summarise(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    return {
        "count": float(len(values)),
        "mean": float(statistics.fmean(values)),
        "p50": percentile(values, 0.50),
        "p90": percentile(values, 0.90),
        "p95": percentile(values, 0.95),
        "min": min(values),
        "max": max(values),
    }


class LocalServer:
    """Run uvicorn in a thread for in-process benchmarking."""

    def __init__(self, app, host: str = "127.0.0.1", port: int = 0) -> None:
        import uvicorn

        if port == 0:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                probe.bind((host, 0))
                port = int(probe.getsockname()[1])
        self.port = port
        self.server = uvicorn.Server(
            uvicorn.Config(app, host=host, port=port, log_level="warning", lifespan="on")
        )
        self.thread = threading.Thread(target=self.server.run, daemon=True, name="bench-server")

    @property
    def url(self) -> str:
        return f"ws://127.0.0.1:{self.port}/tts/stream"

    def __enter__(self) -> "LocalServer":
        self.thread.start()
        deadline = time.monotonic() + 30.0
        while not self.server.started:
            if time.monotonic() > deadline:  # pragma: no cover - environment failure
                raise RuntimeError("Benchmark server did not start within 30 s.")
            time.sleep(0.01)
        return self

    def __exit__(self, *_: object) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=30.0)


async def run_client(
    url: str,
    texts: list[str],
    *,
    jitter_ms: float,
    max_gap_wait_ms: float,
) -> list[dict[str, Any]]:
    from my_tts.client.sinks import NullSink
    from my_tts.client.streaming import StreamingTTSClient

    results: list[dict[str, Any]] = []
    async with StreamingTTSClient(
        url, jitter_ms=jitter_ms, max_gap_wait_ms=max_gap_wait_ms
    ) as client:
        handshake = client.handshake
        assert handshake is not None
        LOGGER.info(
            "handshake: %d Hz, %d frames/chunk (%.1f ms), prebuffer=%d",
            handshake.sample_rate,
            handshake.chunk_frames,
            handshake.chunk_duration_ms,
            handshake.prebuffer_chunks,
        )
        for text in texts:
            result = await client.synthesize(text, NullSink(handshake.sample_rate))
            results.append(result.to_dict())
    return results


def build_report(
    results: list[dict[str, Any]],
    *,
    metadata: dict[str, Any],
    label: str = "",
) -> dict[str, Any]:
    errors = [item["error"] for item in results if item["error"]]
    first_audio = [item["first_audio_ms"] for item in results if item["first_audio_ms"] is not None]
    first_packet = [
        item["first_packet_ms"] for item in results if item["first_packet_ms"] is not None
    ]
    completed = [item["completed_ms"] for item in results if item["completed_ms"] is not None]
    rtf = [item["realtime_factor"] for item in results if item.get("realtime_factor") is not None]
    return {
        "label": label,
        "metadata": metadata,
        "requests": len(results),
        "errors": errors,
        "first_audio_ms": summarise(first_audio),
        "first_packet_ms": summarise(first_packet),
        "completed_ms": summarise(completed),
        "realtime_factor": summarise(rtf),
        "server_realtime_factor": summarise(_server_rtf(results)),
        "skipped_packets": sum(item["jitter"]["skipped"] for item in results),
        "late_packets": sum(item["jitter"]["late"] for item in results),
        "duplicate_packets": sum(item["jitter"]["duplicates"] for item in results),
        "underruns": sum(item["underruns"] for item in results),
        "samples": results,
    }


def _server_rtf(results: list[dict[str, Any]]) -> list[float]:
    """Server synthesis time over audio duration, excluding playback pacing.

    This is the number that answers "can this machine keep up", which the
    client-side ratio cannot: pacing pins the client to ~1.0 whether the server
    is ten times faster or just barely fast enough.
    """

    values: list[float] = []
    for item in results:
        server = item.get("server") or {}
        completed = server.get("completed_ms")
        audio_seconds = item.get("audio_seconds")
        if completed is None or not audio_seconds:
            continue
        values.append((completed / 1000.0) / audio_seconds)
    return values


def _load_app(args: argparse.Namespace):
    """Build the production app, or the deterministic fake used for client checks."""

    if args.fake:
        # The fake pipeline lives in the test package, which is not installed with
        # the runtime package; add the repository root so ``--fake`` works from
        # any working directory.
        import sys as _sys

        root = Path(__file__).resolve().parent.parent
        if str(root) not in _sys.path:
            _sys.path.insert(0, str(root))
        from my_tts.service.app import create_app
        from my_tts.service.session import SessionOptions
        from tests.service_fixtures import service_pipelines

        services, _ = service_pipelines(acoustic_workers=2, vocoder_workers=2)
        options = SessionOptions(
            chunk_frames=args.chunk_frames,
            overlap_frames=args.overlap_frames,
            prebuffer_chunks=args.prebuffer_chunks,
        )
        # The fake records nothing about itself; the fields stay absent rather
        # than invented so a fake report cannot be mistaken for a real one.
        return create_app(services, options), services.close, {"fake": True}

    from my_tts.runtime import build_runtime
    from my_tts.service.app import create_app
    from my_tts.service.session import ServicePipelines, SessionOptions
    from my_tts.utils.config import load_config

    for name in ("acoustic_checkpoint", "vocoder_checkpoint", "vocab"):
        if getattr(args, name, None) is None:
            raise SystemExit(f"--{name.replace('_', '-')} is required without --fake.")

    config_path = args.config
    if config_path is None:
        if not args.derive_config:
            raise SystemExit(
                "--config is required without --fake; pass --derive-config to build one "
                "from the checkpoints instead."
            )
        config_path = derive_config_file(
            acoustic_checkpoint=args.acoustic_checkpoint,
            vocoder_checkpoint=args.vocoder_checkpoint,
            destination=args.derived_config_out
            or Path(tempfile.gettempdir()) / "my_tts_benchmark_config.yaml",
            chunk_frames=args.chunk_frames,
            overlap_frames=args.overlap_frames,
            prebuffer_chunks=args.prebuffer_chunks,
        )
        LOGGER.info("Derived audio/streaming configuration from checkpoints: %s", config_path)

    bundle = build_runtime(
        acoustic_checkpoint=args.acoustic_checkpoint,
        vocoder_checkpoint=args.vocoder_checkpoint,
        vocab_path=args.vocab,
        config_path=config_path,
        device=args.device,
    )
    app_config = load_config(config_path)
    services = ServicePipelines(
        bundle.pipeline_factory(),
        acoustic_workers=args.acoustic_workers,
        vocoder_workers=args.vocoder_workers,
    )
    options = SessionOptions(
        queue_maxsize=app_config.streaming.queue_maxsize,
        session_timeout_seconds=app_config.streaming.session_timeout_seconds,
        chunk_frames=app_config.streaming.chunk_frames,
        overlap_frames=app_config.streaming.overlap_frames,
        prebuffer_chunks=app_config.streaming.prebuffer_chunks,
    )
    return create_app(services, options), services.close, bundle.metadata


def derive_config_file(
    *,
    acoustic_checkpoint: Path,
    vocoder_checkpoint: Path,
    destination: Path,
    chunk_frames: int,
    overlap_frames: int,
    prebuffer_chunks: int,
) -> Path:
    """Write a configuration whose audio section comes from the checkpoints.

    Only values the checkpoints actually pin down are taken from them.  The rest
    (:class:`AppConfig` has fields that no checkpoint records, such as ``f0_min``
    and ``log_floor``) stay at the package defaults, and the streaming section
    follows the command line so the measurement matches what was asked for.

    A ``meta.hop_length`` that disagrees with the generator's own upsampling
    product is rejected rather than silently overridden: the two cannot both be
    right, and picking one would hide a corrupt checkpoint behind plausible
    latency numbers.  ``load_vocoder_checkpoint`` enforces the same equality at
    service start-up, so this is a pre-check, not a second policy.
    """

    from my_tts.models.hifigan import HiFiGANConfig
    from my_tts.runtime import _torch_load, typed_vocoder_config
    from my_tts.utils.config import load_config

    base = load_config(_PACKAGE_CONFIG)

    acoustic = _torch_load(Path(acoustic_checkpoint))
    vocoder = _torch_load(Path(vocoder_checkpoint))
    if acoustic.get("kind") != "acoustic" or vocoder.get("kind") != "vocoder":
        raise SystemExit(
            f"Checkpoint kinds are {acoustic.get('kind')!r} and {vocoder.get('kind')!r}; "
            "expected --acoustic-checkpoint to hold 'acoustic' and "
            "--vocoder-checkpoint to hold 'vocoder'. The two paths look swapped."
        )
    acoustic_config = acoustic.get("config") or {}
    vocoder_config = typed_vocoder_config(vocoder.get("config") or {})
    vocoder_meta = vocoder.get("meta") or {}

    n_mels_acoustic = acoustic_config.get("n_mels", base.audio.n_mels)
    n_mels_vocoder = vocoder_config.get("n_mels", base.audio.n_mels)
    if int(n_mels_acoustic) != int(n_mels_vocoder):
        raise SystemExit(
            f"The checkpoints disagree on the mel layout: acoustic emits "
            f"{n_mels_acoustic} bins, vocoder consumes {n_mels_vocoder}."
        )

    upsample_product = HiFiGANConfig(**vocoder_config).hop_length
    recorded_hop = vocoder_meta.get("hop_length")
    if recorded_hop is not None and int(recorded_hop) != upsample_product:
        raise SystemExit(
            f"The vocoder checkpoint records hop_length={recorded_hop} but its "
            f"upsampling rates multiply to {upsample_product}. The checkpoint is "
            "inconsistent; retrain or re-export it rather than benchmarking it."
        )
    sample_rate = int(vocoder_meta.get("sample_rate", base.audio.sample_rate))

    audio = {
        "sample_rate": sample_rate,
        "n_mels": int(n_mels_acoustic),
        # HiFi-GAN's hop is the product of its upsampling rates.  ``meta`` is not
        # consulted: it is only a copy, and the architecture is the source of
        # truth.
        "hop_length": upsample_product,
        "n_fft": base.audio.n_fft,
        "win_length": base.audio.win_length,
        "fmin": base.audio.fmin,
        "fmax": base.audio.fmax,
        "f0_min": base.audio.f0_min,
        "f0_max": base.audio.f0_max,
        "log_floor": base.audio.log_floor,
    }
    streaming = {
        "chunk_frames": int(chunk_frames),
        "overlap_frames": int(overlap_frames),
        "queue_maxsize": base.streaming.queue_maxsize,
        "prebuffer_chunks": int(prebuffer_chunks),
        "session_timeout_seconds": base.streaming.session_timeout_seconds,
    }
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        yaml.safe_dump({"audio": audio, "streaming": streaming}, sort_keys=False),
        encoding="utf-8",
    )
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fake", action="store_true", help="Benchmark the fake pipeline.")
    parser.add_argument("--acoustic-checkpoint", type=Path, default=None)
    parser.add_argument("--vocoder-checkpoint", type=Path, default=None)
    parser.add_argument("--vocab", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument(
        "--derive-config",
        action="store_true",
        help="Build the audio/streaming section from the checkpoints instead of "
        "reading --config. Required when --config is omitted without --fake.",
    )
    parser.add_argument(
        "--derived-config-out",
        type=Path,
        default=None,
        help="Where to write the derived configuration (defaults to a temp file).",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--text", default=DEFAULT_TEXT)
    parser.add_argument("--text-file", type=Path, default=None)
    parser.add_argument("--requests", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--acoustic-workers", type=int, default=2)
    parser.add_argument("--vocoder-workers", type=int, default=2)
    parser.add_argument("--jitter-ms", type=float, default=80.0)
    parser.add_argument("--max-gap-wait-ms", type=float, default=60.0)
    parser.add_argument("--chunk-frames", type=int, default=20)
    parser.add_argument("--overlap-frames", type=int, default=4)
    parser.add_argument("--prebuffer-chunks", type=int, default=2)
    parser.add_argument(
        "--max-first-audio-ms",
        type=float,
        default=None,
        help="Fail with exit code 1 when p95 first-audio latency exceeds this.",
    )
    parser.add_argument("--output", type=Path, default=None, help="Write the report JSON here.")
    parser.add_argument("--label", default="")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.requests <= 0 or args.warmup < 0:
        parser.error("--requests must be positive and --warmup non-negative.")

    text = args.text
    if args.text_file is not None:
        text = args.text_file.read_text(encoding="utf-8").strip()
    if not text:
        parser.error("Benchmark text is empty.")

    app, closer, runtime_metadata = _load_app(args)
    try:
        with LocalServer(app) as server:
            # Warm-up requests are discarded: the first request pays lazy import
            # and allocator costs that no real user sees twice.
            if args.warmup:
                asyncio.run(
                    run_client(
                        server.url,
                        [text] * args.warmup,
                        jitter_ms=args.jitter_ms,
                        max_gap_wait_ms=args.max_gap_wait_ms,
                    )
                )
            results = asyncio.run(
                run_client(
                    server.url,
                    [text] * args.requests,
                    jitter_ms=args.jitter_ms,
                    max_gap_wait_ms=args.max_gap_wait_ms,
                )
            )
    finally:
        closer()

    report = build_report(
        results,
        metadata={
            "fake": args.fake,
            "jitter_ms": args.jitter_ms,
            "max_gap_wait_ms": args.max_gap_wait_ms,
            "chunk_frames": args.chunk_frames,
            "overlap_frames": args.overlap_frames,
            "prebuffer_chunks": args.prebuffer_chunks,
            "workers": f"{args.acoustic_workers}a/{args.vocoder_workers}v",
            "text_chars": len(text),
            "runtime": runtime_metadata,
        },
        label=args.label,
    )

    _print_summary(report)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        LOGGER.info("Report written to %s", args.output)

    if report["errors"]:
        return 2
    if args.max_first_audio_ms is not None:
        observed = report["first_audio_ms"].get("p95")
        if observed is None or observed > args.max_first_audio_ms:
            LOGGER.error(
                "p95 first-audio latency %s ms exceeds the %.1f ms target.",
                "n/a" if observed is None else f"{observed:.1f}",
                args.max_first_audio_ms,
            )
            return 1
    return 0


def _print_summary(report: dict[str, Any]) -> None:
    print(f"requests={report['requests']} errors={len(report['errors'])}")
    for key in (
        "first_packet_ms",
        "first_audio_ms",
        "completed_ms",
        "realtime_factor",
        "server_realtime_factor",
    ):
        stats = report[key]
        if not stats:
            print(f"{key:18s} n/a")
            continue
        print(
            f"{key:18s} mean={stats['mean']:8.2f} p50={stats['p50']:8.2f} "
            f"p90={stats['p90']:8.2f} p95={stats['p95']:8.2f} max={stats['max']:8.2f}"
        )
    if report["skipped_packets"] or report["late_packets"]:
        print(
            f"jitter             skipped={report['skipped_packets']} "
            f"late={report['late_packets']} duplicates={report['duplicate_packets']}"
        )


if __name__ == "__main__":
    sys.exit(main())
