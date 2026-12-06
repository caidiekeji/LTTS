"""Bilingual frontend tests; real English integration is resource-dependent."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pytest

from my_tts.frontend import (
    BilingualG2P,
    BilingualLanguageDetector,
    BilingualTextFrontend,
    PhonemeVocabulary,
    TextNormalizer,
)
from my_tts.interfaces import Language


class EnglishG2PTestDouble:
    """Deterministic double used only for orchestration and alignment tests."""

    _lexicon = {
        "hello": ("HH", "AH0", "L", "OW1"),
        "world": ("W", "ER1", "L", "D"),
    }

    def __call__(self, text: str) -> Iterable[str]:
        result: list[str] = []
        for index, word in enumerate(text.lower().split()):
            if index:
                result.append(" ")
            result.extend(self._lexicon[word])
        return result


def make_frontend() -> BilingualTextFrontend:
    g2p = BilingualG2P(english_g2p=EnglishG2PTestDouble())
    # Include every symbol emitted by the three test scenarios.
    symbols = {"n", "i3", "h", "ao3", "HH", "AH0", "L", "OW1", "W", "ER1", "D"}
    return BilingualTextFrontend(PhonemeVocabulary.from_symbols(symbols), g2p=g2p)


def test_normalizer_handles_chinese_numbers_year_and_percentage() -> None:
    normalized = TextNormalizer().normalize("我有123元，2026年，准确率93.5%。")

    assert "一百二十三元" in normalized
    assert "二零二六年" in normalized
    assert "百分之九十三点五" in normalized


def test_normalizer_keeps_english_number_context_english() -> None:
    normalized = TextNormalizer().normalize("GPT2 & AI")

    assert normalized == "GPT two and AI"


def test_pure_chinese_emits_initials_finals_and_tones() -> None:
    output = make_frontend().process("你好")

    assert output.phonemes == ("n", "i3", "h", "ao3")
    assert output.language_ids.tolist() == [Language.ZH] * 4
    assert len(output.phoneme_ids) == len(output.phonemes)


def test_pure_english_alignment_with_arpabet_test_double() -> None:
    output = make_frontend().process("hello world")

    assert output.phonemes == (
        "HH", "AH0", "L", "OW1", "<sp>", "W", "ER1", "L", "D"
    )
    assert set(output.language_ids.tolist()) == {Language.EN}


def test_mixed_text_inserts_exactly_one_language_switch() -> None:
    frontend = make_frontend()
    output = frontend.process("你好hello")

    assert output.phonemes.count(PhonemeVocabulary.LANG_SWITCH) == 1
    switch = output.phonemes.index(PhonemeVocabulary.LANG_SWITCH)
    assert output.language_ids[switch] == Language.BOUNDARY
    assert [segment.language for segment in output.segments] == [
        Language.ZH,
        Language.BOUNDARY,
        Language.EN,
    ]
    assert np.array_equal(
        output.phoneme_ids,
        frontend.vocabulary.encode(output.phonemes),
    )


def test_vocabulary_json_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "phoneme2id.json"
    original = PhonemeVocabulary.from_symbols({"n", "i3", "HH", "AH0"})

    original.save(path)
    restored = PhonemeVocabulary.load(path)

    assert dict(restored.phoneme2id) == dict(original.phoneme2id)
    assert restored.encode({"missing"}, strict=False) == [restored.phoneme2id["<unk>"]]
    with pytest.raises(KeyError):
        restored.encode({"missing"}, strict=True)


def test_language_detection_merges_same_script_and_splits_mixed_text() -> None:
    detector = BilingualLanguageDetector()

    segments = detector.detect_segments("hello wonderful world 你好 world")

    assert [(segment.text, segment.language) for segment in segments] == [
        ("hello wonderful world", Language.EN),
        ("你好", Language.ZH),
        ("world", Language.EN),
    ]


def _english_resources_available() -> bool:
    """English G2P needs only the ``cmudict`` package, not NLTK data.

    ``g2p_en``'s perceptron taggers are distributed solely through
    ``nltk.download``; the lexical content they gate is available from PyPI as
    ``cmudict``, so that is the single dependency checked here.
    """

    try:
        import cmudict

        return bool(cmudict.dict())
    except Exception:
        return False


@pytest.mark.skipif(
    not _english_resources_available(),
    reason="The cmudict package is not installed",
)
def test_real_english_g2p_produces_arpabet() -> None:
    from my_tts.interfaces import LanguageSegment

    result = BilingualG2P().convert(LanguageSegment("hello", Language.EN))

    assert result.phonemes == ("HH", "AH0", "L", "OW1")
    assert result.languages == (Language.EN,) * 4


@pytest.mark.skipif(
    not _english_resources_available(),
    reason="The cmudict package is not installed",
)
def test_english_g2p_handles_mixed_sentence_and_punctuation() -> None:
    from my_tts.interfaces import LanguageSegment

    # No POS tagging is performed: the first cmudict entry is used
    # deterministically, which is documented behaviour rather than a guess.
    result = BilingualG2P().convert(
        LanguageSegment("the night settled slowly.", Language.EN)
    )

    # "the" in cmudict is DH AH0 (optionally DH IY0); the space token between
    # words is part of the sequence and must be present.
    assert result.phonemes[:2] == ("DH", "AH0")
    assert result.phonemes[2] == "<sp>"
    assert result.phonemes[3] == "N"
    assert "." in result.phonemes
    assert "<unk>" not in result.phonemes
    assert set(result.languages) == {Language.EN}


@pytest.mark.skipif(
    not _english_resources_available(),
    reason="The cmudict package is not installed",
)
def test_english_g2p_spells_out_of_vocabulary_words() -> None:
    from my_tts.interfaces import LanguageSegment

    # OOV words become letter names instead of a bare placeholder, so the
    # sequence stays pronounceable.
    result = BilingualG2P().convert(LanguageSegment("zzqx", Language.EN))

    assert result.phonemes == ("Z", "IY1", "Z", "IY1", "K", "Y", "UW1",
                               "EH1", "K", "S")


@pytest.mark.skipif(
    not _english_resources_available(),
    reason="The cmudict package is not installed",
)
def test_english_g2p_keeps_word_boundaries_between_words() -> None:
    from my_tts.interfaces import LanguageSegment

    result = BilingualG2P().convert(LanguageSegment("hello world", Language.EN))

    assert result.phonemes == ("HH", "AH0", "L", "OW1", "<sp>", "W", "ER1", "L", "D")
    assert result.languages == (Language.EN,) * 9


@pytest.mark.skipif(
    not _english_resources_available(),
    reason="The cmudict package is not installed",
)
@pytest.mark.skipif(
    not _english_resources_available(),
    reason="The cmudict package is not installed",
)
def test_english_g2p_preserves_leading_and_trailing_punctuation() -> None:
    from my_tts.interfaces import LanguageSegment

    result = BilingualG2P().convert(LanguageSegment("(hello),", Language.EN))

    # Parentheses are not vocabulary symbols, so they are structural only; the
    # comma is a real pause token and must survive at the token's end.
    assert result.phonemes == ("HH", "AH0", "L", "OW1", ",")


@pytest.mark.skipif(
    not _english_resources_available(),
    reason="The cmudict package is not installed",
)
def test_english_g2p_keeps_punctuation_only_tokens() -> None:
    from my_tts.interfaces import LanguageSegment

    result = BilingualG2P().convert(LanguageSegment("hello -- world", Language.EN))

    assert result.phonemes.count("-") == 2
    assert "<unk>" not in result.phonemes
