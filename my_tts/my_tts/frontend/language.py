"""Chinese/English script segmentation with optional probabilistic hints."""

from __future__ import annotations

import re
from dataclasses import dataclass

from langdetect import DetectorFactory, LangDetectException, detect

from my_tts.interfaces import Language, LanguageSegment

DetectorFactory.seed = 0

_HAN = r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_TOKEN_RE = re.compile(
    rf"[{_HAN}]+|[A-Za-z]+(?:['-][A-Za-z]+)*|\s+|.",
    re.DOTALL,
)
_HAN_RE = re.compile(rf"[{_HAN}]")
_LATIN_RE = re.compile(r"[A-Za-z]")


@dataclass(slots=True)
class _MutableSegment:
    language: Language
    text: str


class BilingualLanguageDetector:
    """Split text by Unicode script and merge adjacent same-language tokens.

    ``langdetect`` is intentionally not called on individual Chinese characters
    or punctuation, where its output is unreliable.  Latin spans are checked as
    a diagnostic hint; unsupported detected languages fall back to English G2P
    because this frontend's contract supports only Chinese and English.
    """

    def detect_segments(self, text: str) -> tuple[LanguageSegment, ...]:
        if not text.strip():
            return ()

        segments: list[_MutableSegment] = []
        leading_neutral = ""
        for match in _TOKEN_RE.finditer(text):
            token = match.group(0)
            language = self._token_language(token)
            if language is None:
                if segments:
                    segments[-1].text += token
                else:
                    leading_neutral += token
                continue

            if not segments:
                segments.append(_MutableSegment(language, leading_neutral + token))
                leading_neutral = ""
            elif segments[-1].language == language:
                segments[-1].text += token
            else:
                # Neutral characters stay with the preceding segment.  They
                # are trimmed only at segment edges, never inside English text.
                segments.append(_MutableSegment(language, token))

        result: list[LanguageSegment] = []
        for segment in segments:
            stripped = segment.text.strip()
            if stripped:
                result.append(LanguageSegment(stripped, segment.language))
        return tuple(result)

    def _token_language(self, token: str) -> Language | None:
        if _HAN_RE.search(token):
            return Language.ZH
        if not _LATIN_RE.search(token):
            return None
        try:
            detected = detect(token) if len(token) >= 3 else "en"
        except LangDetectException:
            detected = "en"
        # Latin script is passed to the English G2P even when langdetect labels
        # an acronym or loanword as another language.  This prevents sending
        # Latin text to pypinyin merely because of a noisy statistical guess.
        _ = detected
        return Language.EN
