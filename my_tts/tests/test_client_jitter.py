"""Jitter buffer: ordering, loss, duplicate, prebuffer and pacing behaviour."""

import threading
import time

import pytest

from my_tts.client.jitter import FramePacer, JitterBuffer, PCM16Frame


def frame(seq: int, samples: int = 4) -> PCM16Frame:
    return PCM16Frame(seq=seq, pcm=bytes(samples * 2))


def test_out_of_order_packets_are_played_in_sequence() -> None:
    buffer = JitterBuffer(prebuffer=0)
    for seq in (2, 0, 3, 1):
        buffer.push(frame(seq))

    played = [buffer.pop().seq for _ in range(4)]

    assert played == [0, 1, 2, 3]
    stats = buffer.stats()
    assert stats.received == 4
    assert stats.played == 4
    # seq 3 arrived while seq 0 was still expected, so the worst lag is 3.
    assert stats.max_reorder_lag == 3


def test_duplicate_sequence_is_rejected_and_counted() -> None:
    buffer = JitterBuffer(prebuffer=0)
    assert buffer.push(frame(0)) is True
    assert buffer.push(frame(1)) is True
    assert buffer.push(frame(1)) is True

    played = [buffer.pop().seq, buffer.pop().seq]
    assert played == [0, 1]
    # The duplicate is only detectable once both copies are queued; the count
    # must still be reported so a misbehaving server is visible.
    assert buffer.stats().duplicates == 1


def test_packets_older_than_next_sequence_are_dropped_as_late() -> None:
    buffer = JitterBuffer(prebuffer=0)
    buffer.push(frame(0))
    assert buffer.pop().seq == 0
    assert buffer.push(frame(0)) is False
    assert buffer.stats().late == 1


def test_prebuffer_withholds_audio_until_enough_packets_arrive() -> None:
    buffer = JitterBuffer(prebuffer=2, max_wait_ms=10)
    buffer.push(frame(0))
    assert buffer.pop() is None  # 1 of the required 2 packets
    buffer.push(frame(1))
    # Start-up is released as soon as the prebuffer requirement is met.
    assert [buffer.pop().seq, buffer.pop().seq] == [0, 1]


def test_missing_packet_is_skipped_after_the_bounded_wait() -> None:
    buffer = JitterBuffer(prebuffer=0, max_wait_ms=20)
    buffer.push(frame(0))
    buffer.push(frame(2))
    assert buffer.pop().seq == 0

    started = time.monotonic()
    # seq 1 is missing, so a non-blocking pop cannot skip the hole yet; the
    # bounded wait must decide, not an immediate jump.
    result = buffer.wait_for_seq(1.0)
    elapsed = time.monotonic() - started

    assert result is not None and result.seq == 2
    stats = buffer.stats()
    assert stats.skipped == 1
    # A hole must not block for the whole timeout.
    assert elapsed < 0.9


def test_gap_never_emits_partial_samples() -> None:
    buffer = JitterBuffer(prebuffer=0, max_wait_ms=0)
    buffer.push(frame(0))
    buffer.push(PCM16Frame(seq=3, pcm=bytes(6)))

    played = [buffer.pop(), buffer.pop()]

    assert [item.seq for item in played] == [0, 3]
    for item in played:
        assert len(item.pcm) % 2 == 0
        assert item.samples * 2 == len(item.pcm)
    assert buffer.stats().skipped == 2


def test_end_stream_releases_waiters_without_inventing_audio() -> None:
    buffer = JitterBuffer(prebuffer=4, max_wait_ms=5)
    buffer.push(frame(0))
    buffer.push(frame(1))

    outs: list[object] = []
    waiter = threading.Thread(target=lambda: outs.append(buffer.wait_for_seq(2.0)))
    waiter.start()
    time.sleep(0.05)
    buffer.end_stream()
    waiter.join(timeout=2.0)

    assert not waiter.is_alive()
    assert buffer.ended
    # The waiter must have been woken by ``end_stream`` (not by its 2 s timeout),
    # and both packets that did arrive must still be playable afterwards.
    assert len(outs) == 1
    assert isinstance(outs[0], PCM16Frame) and outs[0].seq == 0
    assert [buffer.pop().seq] == [1]
    assert buffer.pop() is None


def test_push_after_end_is_a_programming_error() -> None:
    buffer = JitterBuffer(prebuffer=0)
    buffer.end_stream()
    with pytest.raises(RuntimeError, match="after the stream"):
        buffer.push(frame(0))


def test_buffer_overflow_raises_instead_of_dropping_audio() -> None:
    buffer = JitterBuffer(prebuffer=0, max_fill=2)
    buffer.push(frame(0))
    buffer.push(frame(1))
    with pytest.raises(BufferError, match="full"):
        buffer.push(frame(2))


def test_pcm16_frame_rejects_odd_byte_lengths_and_negative_seq() -> None:
    with pytest.raises(ValueError, match="even byte length"):
        PCM16Frame(seq=0, pcm=b"\x00")
    with pytest.raises(ValueError, match="non-negative"):
        PCM16Frame(seq=-1, pcm=b"")


def test_concurrent_push_and_pop_preserve_every_packet() -> None:
    buffer = JitterBuffer(prebuffer=0, max_wait_ms=5)
    total = 200
    received: list[int] = []

    def play() -> None:
        while len(received) < total:
            item = buffer.pop() or buffer.wait_for_seq(1.0)
            if item is None:
                break
            received.append(item.seq)

    consumer = threading.Thread(target=play)
    consumer.start()
    # Push with deliberate reordering inside small windows.
    for base in range(0, total, 4):
        window = list(range(base, min(base + 4, total)))
        for seq in reversed(window):
            buffer.push(frame(seq))
    buffer.end_stream()
    consumer.join(timeout=5.0)

    assert received == list(range(total))


def test_frame_pacer_never_reports_progress_before_start() -> None:
    pacer = FramePacer(1000)
    assert pacer.frames_due(now=10.0) == 0
    pacer.start(now=10.0)
    assert pacer.frames_due(now=10.5) == 500
    pacer.record(500)
    assert pacer.frames_due(now=10.5) == 0
    # Being ahead of the clock is reported as a negative remainder, not clamped.
    pacer.record(200)
    assert pacer.frames_due(now=10.5) == -200


def test_frame_pacer_prebuffer_delays_the_clock() -> None:
    pacer = FramePacer(1000, prebuffer_seconds=0.1)
    pacer.start(now=0.0)
    assert pacer.frames_due(now=0.05) == 0
    assert pacer.frames_due(now=0.2) == 100
