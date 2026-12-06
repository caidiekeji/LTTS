"""Request-local incremental text splitting for streaming synthesis."""

from __future__ import annotations

from my_tts.interfaces import TextSplitter


class IncrementalTextSplitter(TextSplitter):
    """Split at sentence punctuation, or at a bounded 30-code-point limit.

    When a hard cut is necessary, a recent clause punctuation mark or whitespace
    is preferred.  A long unbroken token is still cut at exactly ``max_chars``,
    guaranteeing bounded acoustic-model input without dropping any characters.
    """

    _SENTENCE_END = frozenset("。！？!?")
    _CLAUSE_END = frozenset("，、；：,;:\n\r")

    def __init__(self, max_chars: int = 30) -> None:
        if max_chars <= 0:
            raise ValueError("max_chars must be positive.")
        self.max_chars = max_chars
        self._buffer = ""

    def feed(self, text: str) -> list[str]:
        if not isinstance(text, str):
            raise TypeError("TextSplitter.feed expects a string.")
        self._buffer += text
        units: list[str] = []

        while self._buffer:
            self._buffer = self._buffer.lstrip()
            if not self._buffer:
                break
            punctuation_end = self._first_sentence_end(self._buffer)
            if punctuation_end is not None and punctuation_end <= self.max_chars:
                self._emit(punctuation_end, units)
                continue
            if len(self._buffer) >= self.max_chars:
                self._emit(self._forced_cut(self._buffer), units)
                continue
            break
        return units

    def flush(self) -> list[str]:
        """Release the final partial unit; a second flush returns no text."""

        remainder = self._buffer.strip()
        self._buffer = ""
        return [remainder] if remainder else []

    @classmethod
    def _first_sentence_end(cls, text: str) -> int | None:
        for index, char in enumerate(text, start=1):
            if char in cls._SENTENCE_END:
                return index
        return None

    def _forced_cut(self, text: str) -> int:
        candidate = text[: self.max_chars]
        for index in range(len(candidate) - 1, 0, -1):
            if candidate[index] in self._CLAUSE_END:
                return index + 1
        for index in range(len(candidate) - 1, 0, -1):
            if candidate[index].isspace():
                return index
        return self.max_chars

    def _emit(self, end: int, units: list[str]) -> None:
        unit = self._buffer[:end].strip()
        self._buffer = self._buffer[end :]
        if unit:
            units.append(unit)
