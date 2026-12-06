"""Deterministic Unicode, number and symbol normalization."""

from __future__ import annotations

import re
import unicodedata

import cn2an
import inflect

_HAN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_ASCII_LETTER_RE = re.compile(r"[A-Za-z]")
_NUMBER_RE = re.compile(
    r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?"
)

_ENGLISH_SYMBOLS = {
    "&": " and ",
    "@": " at ",
    "+": " plus ",
    "=": " equals ",
    "/": " slash ",
    "\\": " backslash ",
    "_": " underscore ",
    "#": " number ",
    "*": " asterisk ",
    "%": " percent ",
}
_CHINESE_SYMBOLS = {
    "&": " 和 ",
    "@": " at ",
    "+": " 加 ",
    "=": " 等于 ",
    "/": " 斜杠 ",
    "\\": " 反斜杠 ",
    "_": " 下划线 ",
    "#": " 井号 ",
    "*": " 星号 ",
    "%": " 百分之 ",
}
_CLAUSE_BOUNDARIES = "。！？!?；;\n\r"


class TextNormalizer:
    """Normalize bilingual text before language segmentation and G2P.

    Number language is selected from the nearest non-space character.  This
    local rule prevents an English model name inside a Chinese sentence from
    changing the pronunciation of unrelated numbers elsewhere in that sentence.
    """

    def __init__(self) -> None:
        self._inflect = inflect.engine()

    def normalize(self, text: str) -> str:
        if not isinstance(text, str):
            raise TypeError("Text normalization expects a string.")
        # NFKC covers full-width ASCII, compatibility digits and composed
        # Unicode forms without changing the semantic Chinese characters.
        normalized = unicodedata.normalize("NFKC", text)
        normalized = normalized.replace("\u3000", " ")
        normalized = self._replace_numbers(normalized)
        normalized = self._replace_symbols(normalized)
        normalized = re.sub(r"[ \t]+", " ", normalized)
        return normalized.strip()

    def _replace_numbers(self, text: str) -> str:
        def replace(match: re.Match[str]) -> str:
            token = match.group(0)
            chinese = self._has_chinese_context(text, match.start(), match.end())
            numeric = token[:-1] if token.endswith("%") else token
            numeric = numeric.replace(",", "")
            if chinese:
                # Years and long numeric identifiers are read digit by digit;
                # quantities and decimals use standard cardinal pronunciation.
                following = text[match.end() : match.end() + 1]
                digits_only = numeric.lstrip("-").replace(".", "")
                direct = (
                    "." not in numeric
                    and not numeric.startswith("-")
                    and (following == "年" or len(digits_only) >= 7)
                )
                spoken = cn2an.an2cn(numeric, mode="direct" if direct else "low")
                return f"百分之{spoken}" if token.endswith("%") else spoken

            spoken = self._inflect.number_to_words(numeric)
            if token.endswith("%"):
                spoken = f"{spoken} percent"
            # Avoid joining a converted number directly to an English model or
            # product name (for example, ``GPT2`` -> ``GPT two``).
            if match.start() > 0 and _ASCII_LETTER_RE.fullmatch(text[match.start() - 1]):
                spoken = f" {spoken}"
            if match.end() < len(text) and _ASCII_LETTER_RE.fullmatch(text[match.end()]):
                spoken = f"{spoken} "
            return spoken

        return _NUMBER_RE.sub(replace, text)

    def _replace_symbols(self, text: str) -> str:
        def replace(match: re.Match[str]) -> str:
            symbol = match.group(0)
            # Hyphens inside English words and remaining numeric signs are not
            # punctuation to be spoken as an independent English word.
            if symbol == "-":
                before = text[match.start() - 1 : match.start()]
                after = text[match.end() : match.end() + 1]
                if _ASCII_LETTER_RE.fullmatch(before or "") and _ASCII_LETTER_RE.fullmatch(after or ""):
                    return symbol
            if self._has_chinese_context(text, match.start(), match.end()):
                return _CHINESE_SYMBOLS.get(symbol, " ")
            return _ENGLISH_SYMBOLS.get(symbol, " ")

        # Minus is included for non-numeric uses; numeric signs have already
        # been consumed by _replace_numbers.
        return re.sub(r"[&@+=/\\_#*%\-]", replace, text)

    @staticmethod
    def _has_chinese_context(text: str, start: int, end: int) -> bool:
        left = start - 1
        while left >= 0 and text[left].isspace():
            left -= 1
        right = end
        while right < len(text) and text[right].isspace():
            right += 1

        left_char = text[left] if left >= 0 else ""
        right_char = text[right] if right < len(text) else ""
        if _ASCII_LETTER_RE.fullmatch(left_char or "") or _ASCII_LETTER_RE.fullmatch(right_char or ""):
            return False
        if _HAN_RE.fullmatch(left_char or "") or _HAN_RE.fullmatch(right_char or ""):
            return True

        clause_start = max(text.rfind(mark, 0, start) for mark in _CLAUSE_BOUNDARIES) + 1
        clause_ends = [text.find(mark, end) for mark in _CLAUSE_BOUNDARIES]
        clause_ends = [position for position in clause_ends if position >= 0]
        clause_end = min(clause_ends) if clause_ends else len(text)
        return bool(_HAN_RE.search(text[clause_start:clause_end]))
