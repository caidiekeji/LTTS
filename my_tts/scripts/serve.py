"""Start the streaming TTS service from validated checkpoints.

Model assembly lives in :mod:`my_tts.runtime`; this script only parses the
command line, builds the bundle and hands it to uvicorn.  It refuses to start
when a checkpoint is missing or inconsistent, because a service that answers
``/health`` while producing noise is worse than one that does not start.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from my_tts.runtime import CheckpointError, build_runtime
from my_tts.service.app import create_app
from my_tts.service.session import ServicePipelines, SessionOptions
from my_tts.utils.config import load_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acoustic-checkpoint", type=Path, required=True)
    parser.add_argument("--vocoder-checkpoint", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True, help="phoneme2id.json.")
    # The audio/streaming sections ship with the package, so a deployment only has
    # to name its checkpoints; requiring a path here adds a failure mode for no
    # benefit and the script could not start with the checked-in defaults.
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="default.yaml.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cpu", help="Torch device, e.g. cpu or cuda.")
    parser.add_argument(
        "--acoustic-workers",
        type=int,
        default=2,
        help="Pipelines serving frontend+FastSpeech2 concurrently.",
    )
    parser.add_argument(
        "--vocoder-workers",
        type=int,
        default=2,
        help="Pipelines serving HiFi-GAN concurrently.",
    )
    parser.add_argument("--max-pending-requests", type=int, default=64)
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    import uvicorn

    try:
        bundle = build_runtime(
            acoustic_checkpoint=args.acoustic_checkpoint,
            vocoder_checkpoint=args.vocoder_checkpoint,
            vocab_path=args.vocab,
            config_path=args.config,
            device=args.device,
        )
    except (CheckpointError, ValueError, FileNotFoundError) as error:
        logging.error("Cannot assemble the runtime: %s", error)
        return 2

    app_config = load_config(args.config)
    services = ServicePipelines(
        bundle.pipeline_factory(),
        acoustic_workers=args.acoustic_workers,
        vocoder_workers=args.vocoder_workers,
        max_pending_requests=args.max_pending_requests,
    )
    options = SessionOptions(
        queue_maxsize=app_config.streaming.queue_maxsize,
        session_timeout_seconds=app_config.streaming.session_timeout_seconds,
        chunk_frames=app_config.streaming.chunk_frames,
        overlap_frames=app_config.streaming.overlap_frames,
        prebuffer_chunks=app_config.streaming.prebuffer_chunks,
    )
    app = create_app(services, options)
    logging.info(
        "serving on ws://%s:%d/tts/stream at %d Hz (chunk=%d frames, overlap=%d)",
        args.host,
        args.port,
        bundle.sample_rate,
        options.chunk_frames,
        options.overlap_frames,
    )
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    finally:
        services.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
