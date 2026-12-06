"""Real Chinese and English grapheme-to-phoneme conversion."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from pypinyin import Style, pinyin

from my_tts.interfaces import Language, LanguageSegment

_HAN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_SPACE = "<sp>"
_UNKNOWN = "<unk>"


@dataclass(frozen=True, slots=True)
class G2PResult:
    phonemes: tuple[str, ...]
    languages: tuple[Language, ...]

    def __post_init__(self) -> None:
        if len(self.phonemes) != len(self.languages):
            raise ValueError("G2P phonemes and language labels must align.")


class CmudictEnglishG2P:
    """ARPAbet English G2P backed by the ``cmudict`` package.

    Why not ``g2p_en``
    ------------------
    ``g2p_en`` requires three NLTK data packages, and the perceptron taggers are
    only distributed through ``nltk.download``.  On a machine where that host is
    unreachable the taggers cannot be installed, while ``cmudict`` itself is
    available as a normal PyPI package with identical lexical content.

    The tagger exists to choose among *alternative* pronunciations using part of
    speech (e.g. noun/verb ``read``).  This class does no POS tagging, so when a
    word has several entries it deterministically uses the **first** one.  That
    is an explicit, documented limitation: pronunciations are never invented,
    they come from cmudict, but heteronyms may use the wrong variant.

    Out-of-vocabulary words fall back to spelling out letter names (``A`` ->
    ``EY1``).  If a letter name is also absent the token becomes ``<unk>``.
    """

    # Character names used when a word is not in cmudict; these keep OOV words
    # pronounceable instead of emitting a placeholder.
    _LETTER_NAMES = {
        "a": "EY1", "b": "B IY1", "c": "S IY1", "d": "D IY1", "e": "IY1",
        "f": "EH1 F", "g": "JH IY1", "h": "EY1 CH", "i": "AY1", "j": "JH EY1",
        "k": "K EY1", "l": "EH1 L", "m": "EH1 M", "n": "EH1 N", "o": "OW1",
        "p": "P IY1", "q": "K Y UW1", "r": "AA1 R", "s": "EH1 S", "t": "T IY1",
        "u": "Y UW1", "v": "V IY1", "w": "D AH1 B AH0 L Y UW0",
        "x": "EH1 K S", "y": "W AY1", "z": "Z IY1",
    }

    def __init__(self) -> None:
        self._dictionary: dict[str, list[list[str]]] | None = None

    def _load(self) -> dict[str, list[list[str]]]:
        if self._dictionary is None:
            try:
                import cmudict
            except ImportError as error:  # pragma: no cover - install-time issue
                raise RuntimeError(
                    "English G2P requires the 'cmudict' package. "
                    "Install it with: pip install cmudict"
                ) from error
            self._dictionary = cmudict.dict()
            if not self._dictionary:
                raise RuntimeError("cmudict loaded an empty dictionary.")
        return self._dictionary

    # Punctuation kept as an explicit pause token.  The set is deliberately the
    # intersection with the shared vocabulary: a symbol absent from the
    # vocabulary would be encoded as ``<unk>`` and train the model on a fake
    # phone, so parentheses/brackets are dropped instead of tokenized.
    _PUNCTUATION = set("。！？，、；：,.!?;:'\"-…")
    _STRIP_CHARS = "".join(sorted(_PUNCTUATION)) + " \t\n\r()[]“”‘’—–"

    def __call__(self, text: str) -> tuple[str, ...]:
        dictionary = self._load()
        result: list[str] = []
        for token in text.split():
            core = token.strip(self._STRIP_CHARS)
            if result and core:
                # Whitespace separated words must be separated by a real space
                # token; without it the acoustic model sees one merged phone run
                # and loses the word boundary entirely.
                result.append(_SPACE)
            if not core:
                # The token was pure punctuation: keep each symbol as a pause.
                result.extend(char for char in token if char in self._PUNCTUATION)
                continue
            # ``strip`` removes both ends, so prefix and suffix are recovered
            # from the original token instead of assuming leading punctuation
            # occupies no characters.
            lead_start = token.index(core)
            lead_end = lead_start + len(core)
            result.extend(char for char in token[:lead_start] if char in self._PUNCTUATION)
            result.extend(self._word(dictionary, core))
            result.extend(char for char in token[lead_end:] if char in self._PUNCTUATION)
        return tuple(result)

    def _word(self, dictionary: dict[str, list[list[str]]], word: str) -> list[str]:
        entries = dictionary.get(word.lower())
        if entries:
            # Deterministic: first cmudict entry.  No POS disambiguation.
            return list(entries[0])
        spelled: list[str] = []
        for char in word.lower():
            name = self._LETTER_NAMES.get(char)
            if name is None:
                return [PhonemeVocabularyUnk]
            spelled.extend(name.split())
        return spelled


# Module-level marker matching the vocabulary's unknown symbol.
PhonemeVocabularyUnk = "<unk>"


class BilingualG2P:
    """Convert Chinese to initial/final+tone and English to ARPAbet.

    English conversion is lazy so Chinese-only preprocessing does not require
    any English dictionary.  A callable can be injected for isolated unit tests;
    production construction uses :class:`CmudictEnglishG2P`.
    """

    def __init__(
        self,
        english_g2p: Callable[[str], Iterable[str]] | None = None,
    ) -> None:
        self._english_g2p = english_g2p

    def convert(self, segment: LanguageSegment) -> G2PResult:
        if segment.language == Language.ZH:
            phonemes = self._chinese(segment.text)
        elif segment.language == Language.EN:
            phonemes = self._english(segment.text)
        else:
            raise ValueError("Boundary markers are inserted by TextFrontend, not G2P.")
        return G2PResult(
            phonemes=phonemes,
            languages=(segment.language,) * len(phonemes),
        )

    def _chinese(self, text: str) -> tuple[str, ...]:
        # Calling pypinyin on the whole segment preserves contextual polyphonic
        # pronunciation; converting character-by-character would lose it.
        initials = pinyin(
            text,
            style=Style.INITIALS,
            neutral_tone_with_five=True,
            errors=list,
        )
        finals = pinyin(
            text,
            style=Style.FINALS_TONE3,
            neutral_tone_with_five=True,
            errors=list,
        )
        if len(initials) != len(finals):
            raise RuntimeError("pypinyin returned misaligned initial/final sequences.")

        result: list[str] = []
        for initial_item, final_item in zip(initials, finals, strict=True):
            initial = initial_item[0]
            final = final_item[0]
            if initial == final and not _HAN_RE.search(initial):
                self._append_non_chinese(result, initial)
                continue
            if initial:
                result.append(initial)
            if final:
                result.append(final)
        return tuple(result)

    def _english(self, text: str) -> tuple[str, ...]:
        converter = self._get_english_converter()
        raw_phonemes = converter(text)
        result: list[str] = []
        for phoneme in raw_phonemes:
            token = str(phoneme)
            self._append_non_chinese(result, token)
        return tuple(result)

    @staticmethod
    def _append_non_chinese(result: list[str], token: str) -> None:
        if not token:
            return
        if token.isspace():
            if result and result[-1] != _SPACE:
                result.append(_SPACE)
            return
        # g2p_en emits ARPAbet in uppercase with stress digits.  Punctuation is
        # retained as an explicit pause token and therefore enters the shared
        # vocabulary just like any phoneme.  Unsupported symbols become <unk>
        # instead of silently entering the acoustic vocabulary as fake phones.
        if token == _SPACE:
            if result and result[-1] != _SPACE:
                result.append(_SPACE)
            return
        upper = token.upper()
        is_arpabet = re.fullmatch(r"[A-Z]{1,3}[012]?", upper) is not None
        if is_arpabet:
            result.append(upper)
        elif token in "。！？，、；：,.!?;:'\"-()…":
            result.append(token)
        else:
            result.append(_UNKNOWN)

    def _get_english_converter(self) -> Callable[[str], Iterable[str]]:
        if self._english_g2p is not None:
            return self._english_g2p

        # cmudict is imported lazily so Chinese-only pipelines never load a
        # 126k-entry pronunciation dictionary.
        self._english_g2p = CmudictEnglishG2P()
        return self._english_g2p
