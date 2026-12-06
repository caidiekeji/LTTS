"""End-to-end bilingual frontend aligned with acoustic-model inputs."""

from __future__ import annotations

import numpy as np

from my_tts.frontend.g2p import BilingualG2P
from my_tts.frontend.language import BilingualLanguageDetector
from my_tts.frontend.normalizer import TextNormalizer
from my_tts.frontend.splitter import IncrementalTextSplitter
from my_tts.frontend.vocabulary import PhonemeVocabulary
from my_tts.interfaces import (
    FrontendOutput,
    Language,
    LanguageSegment,
    TextFrontend,
    TextSplitter,
)


class BilingualTextFrontend(TextFrontend):
    """Normalize, detect, phonemize and encode one synthesis unit."""

    def __init__(
        self,
        vocabulary: PhonemeVocabulary,
        normalizer: TextNormalizer | None = None,
        detector: BilingualLanguageDetector | None = None,
        g2p: BilingualG2P | None = None,
        *,
        strict_unknown: bool = False,
    ) -> None:
        self._vocabulary = vocabulary
        self._normalizer = normalizer or TextNormalizer()
        self._detector = detector or BilingualLanguageDetector()
        self._g2p = g2p or BilingualG2P()
        self._strict_unknown = strict_unknown

    @property
    def vocabulary(self) -> PhonemeVocabulary:
        return self._vocabulary

    def splitter(self) -> TextSplitter:
        """Each splitter owns its own buffer; sharing one would mix requests."""

        return IncrementalTextSplitter()

    def process(self, text: str) -> FrontendOutput:
        normalized = self._normalizer.normalize(text)
        source_segments = self._detector.detect_segments(normalized)
        if not source_segments:
            raise ValueError("No speakable Chinese or English text was found.")

        phonemes: list[str] = []
        languages: list[Language] = []
        output_segments: list[LanguageSegment] = []
        for index, segment in enumerate(source_segments):
            if index:
                # Exactly one explicit boundary is inserted at each transition;
                # it receives the dedicated language embedding ID 2.
                phonemes.append(PhonemeVocabulary.LANG_SWITCH)
                languages.append(Language.BOUNDARY)
                output_segments.append(
                    LanguageSegment(PhonemeVocabulary.LANG_SWITCH, Language.BOUNDARY)
                )

            converted = self._g2p.convert(segment)
            if not converted.phonemes:
                raise ValueError(f"G2P produced no symbols for {segment.text!r}.")
            phonemes.extend(converted.phonemes)
            languages.extend(converted.languages)
            output_segments.append(segment)

        ids = self._vocabulary.encode(phonemes, strict=self._strict_unknown)
        return FrontendOutput(
            phoneme_ids=np.asarray(ids, dtype=np.int64),
            language_ids=np.asarray(languages, dtype=np.int64),
            phonemes=tuple(phonemes),
            segments=tuple(output_segments),
        )
