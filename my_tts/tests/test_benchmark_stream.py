"""Tests for the streaming benchmark harness.

The benchmark is a measuring instrument, so two properties matter more than its
speed numbers:

* it must refuse to measure the wrong thing - swapped checkpoints, a generator
  whose declared hop contradicts its own architecture, or a missing
  configuration must all fail with a message that names the problem instead of
  producing a plausible-looking table;
* its numbers must be traceable - every report records the runtime metadata it
  was measured against.

A full ``main()`` run is exercised against the fake pipeline so the reporting
path itself is covered without depending on trained weights.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest
import yaml

from my_tts.models import FastSpeech2, HiFiGANConfig, HiFiGANGenerator
from my_tts.models.fastspeech2 import FastSpeech2Config
from my_tts.runtime import checkpoint_meta, save_checkpoint
from my_tts.utils.config import load_config
from scripts import benchmark_stream


def _write_pair(
    directory: Path,
    *,
    vocab_size: int = 16,
    vocoder_hop_meta: int | None = None,
) -> tuple[Path, Path]:
    """Write an acoustic/vocoder pair that ``build_runtime`` accepts."""

    acoustic_config = FastSpeech2Config(
        vocab_size=vocab_size,
        n_mels=8,
        d_model=16,
        d_ff=32,
        n_heads=2,
        encoder_layers=1,
        decoder_layers=1,
        kernel_size=3,
        duration_layers=1,
        variance_layers=1,
        dropout=0.0,
    )
    vocoder_config = HiFiGANConfig(
        n_mels=8,
        upsample_rates=(2, 2),
        upsample_kernel_sizes=(4, 4),
        upsample_initial_channel=8,
        resblock_kernel_sizes=(3, 3, 3),
        resblock_dilations=(1, 1),
        discriminator_periods=(2, 3),
    )
    hop = vocoder_config.hop_length
    acoustic_path = save_checkpoint(
        directory / "acoustic.pt",
        kind="acoustic",
        model=FastSpeech2(acoustic_config),
        config=acoustic_config,
        meta=checkpoint_meta(
            sample_rate=16000, n_mels=8, hop_length=hop, vocab_size=vocab_size
        ),
    )
    vocoder_path = save_checkpoint(
        directory / "vocoder.pt",
        kind="vocoder",
        model=HiFiGANGenerator(vocoder_config),
        config=vocoder_config,
        meta=checkpoint_meta(
            sample_rate=16000,
            n_mels=8,
            hop_length=hop if vocoder_hop_meta is None else vocoder_hop_meta,
            vocab_size=vocab_size,
        ),
    )
    return acoustic_path, vocoder_path


def test_percentile_matches_linear_interpolation() -> None:
    values = [10.0, 20.0, 30.0, 40.0]
    assert benchmark_stream.percentile(values, 0.0) == 10.0
    assert benchmark_stream.percentile(values, 1.0) == 40.0
    # 0.5 * (4 - 1) = 1.5 -> halfway between the 2nd and 3rd sample.
    assert benchmark_stream.percentile(values, 0.5) == pytest.approx(25.0)
    assert benchmark_stream.percentile([7.0], 0.95) == 7.0


def test_percentile_rejects_empty_sample_and_bad_fraction() -> None:
    with pytest.raises(ValueError, match="empty sample"):
        benchmark_stream.percentile([], 0.5)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        benchmark_stream.percentile([1.0], 1.5)


def test_derived_config_profiles_the_checkpoints(tmp_path: Path) -> None:
    acoustic_path, vocoder_path = _write_pair(tmp_path)

    derived = benchmark_stream.derive_config_file(
        acoustic_checkpoint=acoustic_path,
        vocoder_checkpoint=vocoder_path,
        destination=tmp_path / "derived.yaml",
        chunk_frames=12,
        overlap_frames=3,
        prebuffer_chunks=2,
    )

    config = load_config(derived)
    # hop comes from the architecture (2 * 2), not from a copied meta field.
    assert config.audio.hop_length == 4
    assert config.audio.n_mels == 8
    assert config.audio.sample_rate == 16000
    # The streaming section must follow the command line, otherwise the
    # measurement describes a different service than the one asked for.
    assert config.streaming.chunk_frames == 12
    assert config.streaming.overlap_frames == 3
    assert config.streaming.prebuffer_chunks == 2

    written = yaml.safe_load(derived.read_text(encoding="utf-8"))
    assert set(written) == {"audio", "streaming"}


def test_derived_config_base_fields_are_preserved(tmp_path: Path) -> None:
    """Fields no checkpoint records must survive from the package defaults."""

    acoustic_path, vocoder_path = _write_pair(tmp_path)
    derived = benchmark_stream.derive_config_file(
        acoustic_checkpoint=acoustic_path,
        vocoder_checkpoint=vocoder_path,
        destination=tmp_path / "derived.yaml",
        chunk_frames=20,
        overlap_frames=4,
        prebuffer_chunks=2,
    )

    defaults = load_config(benchmark_stream._PACKAGE_CONFIG)
    config = load_config(derived)
    assert config.audio.f0_min == defaults.audio.f0_min
    assert config.audio.log_floor == defaults.audio.log_floor
    assert config.streaming.session_timeout_seconds == defaults.streaming.session_timeout_seconds


def test_derived_config_rejects_swapped_checkpoints(tmp_path: Path) -> None:
    acoustic_path, vocoder_path = _write_pair(tmp_path)

    with pytest.raises(SystemExit, match="look swapped"):
        benchmark_stream.derive_config_file(
            acoustic_checkpoint=vocoder_path,
            vocoder_checkpoint=acoustic_path,
            destination=tmp_path / "derived.yaml",
            chunk_frames=20,
            overlap_frames=4,
            prebuffer_chunks=2,
        )


def test_derived_config_rejects_hop_contradicting_architecture(tmp_path: Path) -> None:
    """A corrupt meta must stop the run instead of being silently overridden."""

    acoustic_path, vocoder_path = _write_pair(tmp_path, vocoder_hop_meta=256)

    with pytest.raises(SystemExit, match="multiply to 4"):
        benchmark_stream.derive_config_file(
            acoustic_checkpoint=acoustic_path,
            vocoder_checkpoint=vocoder_path,
            destination=tmp_path / "derived.yaml",
            chunk_frames=20,
            overlap_frames=4,
            prebuffer_chunks=2,
        )


def test_derived_config_rejects_mel_layout_mismatch(tmp_path: Path) -> None:
    acoustic_path, vocoder_path = _write_pair(tmp_path)
    # Rewrite the vocoder with a different mel count; the two halves can no
    # longer describe the same audio pipeline.
    vocoder = HiFiGANConfig(
        n_mels=10,
        upsample_rates=(2, 2),
        upsample_kernel_sizes=(4, 4),
        upsample_initial_channel=8,
        resblock_kernel_sizes=(3, 3, 3),
        resblock_dilations=(1, 1),
        discriminator_periods=(2, 3),
    )
    save_checkpoint(
        vocoder_path,
        kind="vocoder",
        model=HiFiGANGenerator(vocoder),
        config=vocoder,
        meta=checkpoint_meta(sample_rate=16000, n_mels=10, hop_length=4, vocab_size=16),
    )

    with pytest.raises(SystemExit, match="mel layout"):
        benchmark_stream.derive_config_file(
            acoustic_checkpoint=acoustic_path,
            vocoder_checkpoint=vocoder_path,
            destination=tmp_path / "derived.yaml",
            chunk_frames=20,
            overlap_frames=4,
            prebuffer_chunks=2,
        )


def test_main_requires_checkpoints_without_fake() -> None:
    with pytest.raises(SystemExit, match="acoustic-checkpoint is required"):
        benchmark_stream.main([])


def test_main_requires_config_or_derive_flag(tmp_path: Path) -> None:
    acoustic_path, vocoder_path = _write_pair(tmp_path)
    vocab = tmp_path / "phoneme2id.json"
    vocab.write_text(
        json.dumps({f"p{i}": i for i in range(16)}, ensure_ascii=False), encoding="utf-8"
    )

    with pytest.raises(SystemExit, match="--derive-config"):
        benchmark_stream.main(
            [
                "--acoustic-checkpoint",
                str(acoustic_path),
                "--vocoder-checkpoint",
                str(vocoder_path),
                "--vocab",
                str(vocab),
            ]
        )


def test_fake_run_reports_percentiles(tmp_path: Path) -> None:
    report_path = tmp_path / "report.json"

    exit_code = benchmark_stream.main(
        [
            "--fake",
            "--requests",
            "3",
            "--warmup",
            "0",
            "--output",
            str(report_path),
        ]
    )

    assert exit_code == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["requests"] == 3
    assert report["errors"] == []
    # A fake report states that it is fake and records no runtime metadata, so
    # it can never be mistaken for a measurement of real weights.
    assert report["metadata"]["fake"] is True
    assert report["metadata"]["runtime"] == {"fake": True}
    for key in ("first_packet_ms", "first_audio_ms", "completed_ms", "realtime_factor"):
        stats = report[key]
        assert stats["count"] == 3.0
        assert stats["min"] <= stats["p50"] <= stats["p95"] <= stats["max"]
    # The fake pipeline is instantaneous, so latency is dominated by framing.
    assert report["first_packet_ms"]["p95"] < 1000.0


def test_first_audio_budget_is_enforced(tmp_path: Path) -> None:
    """An impossible budget must fail the run, so CI notices a regression."""

    exit_code = benchmark_stream.main(
        [
            "--fake",
            "--requests",
            "2",
            "--warmup",
            "0",
            "--max-first-audio-ms",
            "0.0001",
        ]
    )

    assert exit_code == 1


def test_report_carries_runtime_metadata() -> None:
    """``build_report`` must echo what it was given, unmodified."""

    metadata = {"sample_rate": 16000, "hop_length": 4, "n_mels": 8}
    report = benchmark_stream.build_report(
        [
            {
                "error": None,
                "first_packet_ms": 12.0,
                "first_audio_ms": 20.0,
                "completed_ms": 900.0,
                "audio_seconds": 1.0,
                "realtime_factor": 0.9,
                "underruns": 2,
                "jitter": {"skipped": 0, "late": 1, "duplicates": 0},
                "server": {
                    "first_packet_ms": 11.0,
                    "completed_ms": 200.0,
                    "chunk_count": 4,
                    "error": None,
                },
            }
        ],
        metadata=metadata,
        label="unit",
    )

    assert report["metadata"] == metadata
    assert report["late_packets"] == 1
    assert report["underruns"] == 2
    assert report["first_audio_ms"]["p95"] == pytest.approx(20.0)
    # Client RTF is pinned near 1 by pacing; the server ratio is the throughput
    # signal and must be derived from the server's own timing.
    assert report["realtime_factor"]["p95"] == pytest.approx(0.9)
    assert report["server_realtime_factor"]["p95"] == pytest.approx(0.2)


def test_server_realtime_factor_skips_requests_without_server_timing() -> None:
    """A missing server ``end`` must drop the sample, not divide by zero."""

    values = benchmark_stream._server_rtf(
        [
            {"audio_seconds": 1.0, "server": None},
            {"audio_seconds": 0.0, "server": {"completed_ms": 5.0}},
            {"audio_seconds": 2.0, "server": {"completed_ms": None}},
            {"audio_seconds": 2.0, "server": {"completed_ms": 500.0}},
        ]
    )

    assert values == [pytest.approx(0.25)]


def test_vocoder_config_asdict_excludes_hop() -> None:
    """Documents *why* the derivation reads upsample rates instead of meta.

    ``hop_length`` is a derived property, so it never appears in a checkpoint's
    serialised config; anything that needs it must compute it.
    """

    config = HiFiGANConfig(
        n_mels=8,
        upsample_rates=(2, 2),
        upsample_kernel_sizes=(4, 4),
        upsample_initial_channel=8,
        resblock_kernel_sizes=(3, 3, 3),
        resblock_dilations=(1, 1),
        discriminator_periods=(2, 3),
    )
    assert "hop_length" not in asdict(config)
    assert config.hop_length == 4
