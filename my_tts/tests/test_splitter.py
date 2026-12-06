"""Incremental splitting tests with exact character-conservation checks."""

from my_tts.frontend.splitter import IncrementalTextSplitter


def test_incremental_buffer_preserves_cross_feed_sentence() -> None:
    splitter = IncrementalTextSplitter()

    assert splitter.feed("你好") == []
    assert splitter.feed("世界") == []
    assert splitter.feed("。下一句") == ["你好世界。"]
    assert splitter.flush() == ["下一句"]
    assert splitter.flush() == []


def test_unpunctuated_text_is_forced_to_thirty_characters() -> None:
    splitter = IncrementalTextSplitter(max_chars=30)
    text = "中" * 65

    units = splitter.feed(text)
    units.extend(splitter.flush())

    assert [len(unit) for unit in units] == [30, 30, 5]
    assert "".join(units) == text


def test_sentence_beyond_limit_cannot_bypass_hard_cut() -> None:
    splitter = IncrementalTextSplitter(max_chars=30)
    text = "中" * 40 + "。"

    units = splitter.feed(text)
    units.extend(splitter.flush())

    assert [len(unit) for unit in units] == [30, 11]
    assert "".join(units) == text


def test_soft_punctuation_is_preferred_at_forced_boundary() -> None:
    splitter = IncrementalTextSplitter(max_chars=10)

    units = splitter.feed("一二三四,五六七八九十")

    assert units == ["一二三四,"]
    assert splitter.flush() == ["五六七八九十"]


def test_english_whitespace_boundary_does_not_split_a_word() -> None:
    splitter = IncrementalTextSplitter(max_chars=12)

    units = splitter.feed("hello wonderful world")
    units.extend(splitter.flush())

    assert units == ["hello", "wonderful", "world"]
