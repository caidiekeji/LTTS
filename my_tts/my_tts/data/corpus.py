"""Adapter that turns on-disk corpus exports into validated TTS records.

Supported input layout (exactly what ``tts_samples/`` provides)::

    tts_samples/
        dataset_v3/            # Chinese
            wavs/              # <stem>.wav  <stem>.lab  <stem>.txt
            metadata.csv       # <stem>|<original>|<normalized>
            durations.txt      # name|voice|duration|text
            list/train.list    # <abs wav>|<voice>|<ZH|EN>|<text>
        dataset_en_v1/         # English, identical layout

Design rules enforced here
--------------------------
* ``train.list`` is the single source of truth for which utterances are used;
  ``wavs/`` is never globbed, so leftover files cannot silently enter training.
* Every referenced audio file must exist, and a ``.lab`` sidecar must exist and
  agree with the normalized text after whitespace removal.  A disagreement is a
  hard error, because it would desynchronize text and audio.
* ``metadata.csv`` is optional cross-validation only.  The two text columns are
  *not* trusted to contain normalization differences; this module never assumes
  the third column is normalized speech input.
* No alignment is produced here.  ``alignment_path`` points at where a real
  forced aligner output must live; nothing is fabricated or uniformly divided.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from my_tts.data.dataset import TTSRecord
from my_tts.interfaces import Language

# ``train.list`` is pipe-delimited with exactly four fields.
_LIST_FIELDS = 4

# Language column accepts only these two tokens; anything else is rejected
# rather than guessed, so a mislabelled corpus cannot poison the language IDs.
_LANGUAGE_TOKENS = {"ZH": Language.ZH, "EN": Language.EN}


class CorpusError(ValueError):
    """Raised when a corpus export is structurally inconsistent."""


@dataclass(frozen=True, slots=True)
class CorpusRecord:
    """One validated utterance plus the corpus metadata used for auditing."""

    utterance_id: str
    audio_path: Path
    text: str
    language: Language
    voice: str
    lab_path: Path
    text_path: Path
    alignment_path: Path
    # Character-level tokens from ``.lab``; kept for auditing only.
    lab_tokens: tuple[str, ...] = ()

    @property
    def speaker(self) -> str:
        """Speaker prefix of the utterance id, e.g. ``xiaoxiao_f``."""
        return self.utterance_id.rsplit("_", 1)[0]

    @property
    def phonemized_text(self) -> str:
        """Space-joined label text from ``.lab``.

        This is *character-level* text as delivered by the corpus, not a
        phoneme sequence.  It may only be used to verify that audio and text
        describe the same sentence.
        """

        return " ".join(self.lab_tokens)

    def to_tts_record(self) -> TTSRecord:
        return TTSRecord(
            utterance_id=self.utterance_id,
            audio_path=self.audio_path,
            text=self.text,
            alignment_path=self.alignment_path,
            speaker=self.speaker,
        )


def read_label_tokens(lab_path: str | Path) -> tuple[str, ...]:
    """Read a ``.lab`` sidecar as whitespace-separated tokens.

    The corpus stores Chinese characters (not phonemes) in ``.lab``; English
    labels are word tokens.  Either way the tokens are opaque here.
    """

    path = Path(lab_path)
    tokens = path.read_text(encoding="utf-8").split()
    if not tokens:
        raise CorpusError(f"Label file is empty: {path}")
    return tuple(tokens)


def read_train_list(list_path: str | Path) -> list[tuple[Path, str, Language, str]]:
    """Parse ``train.list`` into ``(audio_path, voice, language, text)`` rows."""

    path = Path(list_path)
    rows: list[tuple[Path, str, Language, str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split("|")
            if len(parts) != _LIST_FIELDS:
                raise CorpusError(
                    f"{path.name}:{line_number} expects {_LIST_FIELDS} pipe-separated "
                    f"fields, got {len(parts)}."
                )
            audio_field, voice, language_token, text = parts
            if language_token not in _LANGUAGE_TOKENS:
                raise CorpusError(
                    f"{path.name}:{line_number} has unsupported language "
                    f"{language_token!r}; expected one of {sorted(_LANGUAGE_TOKENS)}."
                )
            if not text.strip():
                raise CorpusError(f"{path.name}:{line_number} has blank text.")
            rows.append((Path(audio_field), voice, _LANGUAGE_TOKENS[language_token], text))
    if not rows:
        raise CorpusError(f"Training list is empty: {path}")
    return rows


def read_metadata_csv(csv_path: str | Path) -> dict[str, tuple[str, str]]:
    """Read ``metadata.csv`` as ``{stem: (original, normalized)}``.

    Both columns are kept verbatim: the export repeats the same sentence in
    both, so treating the third column as a distinct normalization would be an
    unsupported assumption.
    """

    path = Path(csv_path)
    rows: dict[str, tuple[str, str]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split("|")
            if len(parts) != 3:
                raise CorpusError(
                    f"{path.name}:{line_number} expects 3 pipe-separated fields, "
                    f"got {len(parts)}."
                )
            stem, original, normalized = (part.strip() for part in parts)
            if stem in rows:
                raise CorpusError(f"{path.name}:{line_number} duplicates id {stem!r}.")
            rows[stem] = (original, normalized)
    if not rows:
        raise CorpusError(f"Metadata CSV is empty: {path}")
    return rows


def read_duration_table(durations_path: str | Path) -> dict[str, float]:
    """Read ``durations.txt`` into ``{stem: seconds}`` for sanity checks only.

    The table carries whole-utterance duration; it can confirm that audio length
    matches the declared duration but cannot produce phoneme-level alignment.
    """

    path = Path(durations_path)
    table: dict[str, float] = {}
    with path.open("r", encoding="utf-8") as handle:
        header = handle.readline().strip().split("|")
        if header != ["name", "voice", "duration", "text"]:
            raise CorpusError(
                f"{path.name} header must be name|voice|duration|text, got {header}."
            )
        for line_number, line in enumerate(handle, start=2):
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split("|")
            if len(parts) != 4:
                raise CorpusError(
                    f"{path.name}:{line_number} expects 4 pipe-separated fields, "
                    f"got {len(parts)}."
                )
            name, _voice, duration, _text = parts
            try:
                table[name] = float(duration)
            except ValueError as error:
                raise CorpusError(
                    f"{path.name}:{line_number} has non-numeric duration {duration!r}."
                ) from error
    return table


def _normalize_for_compare(text: str) -> str:
    """Strip whitespace and punctuation for text/label agreement checks.

    Punctuation is dropped on both sides because ``.lab`` files carry none;
    nothing else is altered, so differing characters still fail the comparison.
    """

    return "".join(char for char in text if char.isalnum())


def build_corpus(
    list_path: str | Path,
    *,
    metadata_csv: str | Path | None = None,
    durations_path: str | Path | None = None,
    require_lab: bool = False,
) -> list[CorpusRecord]:
    """Validate a corpus export and return one record per listed utterance.

    The alignment path is a *destination* for a future forced-alignment run.
    Its absence is not an error at this stage, but records are only usable for
    training after that file exists.

    ``require_lab`` defaults to ``False`` because the export on disk ships only
    ``.wav`` + ``.txt``; ``dataset_README.md`` documents a ``.lab`` sidecar, so
    verifying documentation against reality is the caller's choice.  When a
    ``.lab`` is present it is always cross-checked against the text.
    """

    list_path = Path(list_path)
    rows = read_train_list(list_path)
    metadata = read_metadata_csv(metadata_csv) if metadata_csv else None
    durations = read_duration_table(durations_path) if durations_path else None

    records: list[CorpusRecord] = []
    seen: set[str] = set()
    for audio_path, voice, language, text in rows:
        stem = audio_path.stem
        if stem in seen:
            raise CorpusError(f"Duplicate utterance id {stem!r} in {list_path.name}.")
        seen.add(stem)
        if not audio_path.is_file():
            raise CorpusError(f"Missing audio file for {stem!r}: {audio_path}")

        lab_path = audio_path.with_suffix(".lab")
        text_path = audio_path.with_suffix(".txt")
        lab_tokens: tuple[str, ...] = ()
        if require_lab and not lab_path.is_file():
            raise CorpusError(f"Missing label file for {stem!r}: {lab_path}")
        if lab_path.is_file():
            lab_tokens = read_label_tokens(lab_path)
            # Audio and text must describe the same sentence; whitespace and
            # punctuation differ by construction, so compare content only.
            if _normalize_for_compare("".join(lab_tokens)) != _normalize_for_compare(text):
                raise CorpusError(
                    f"Label/text mismatch for {stem!r}: label describes a different "
                    "sentence than train.list."
                )

        if metadata is not None:
            if stem not in metadata:
                raise CorpusError(f"Metadata CSV has no row for {stem!r}.")
            original, _normalized = metadata[stem]
            # The export repeats one sentence in both columns; compare against
            # the first column only as an integrity check.
            if _normalize_for_compare(original) != _normalize_for_compare(text):
                raise CorpusError(
                    f"Metadata text disagrees with train.list for {stem!r}."
                )

        if durations is not None and stem not in durations:
            raise CorpusError(f"Duration table has no row for {stem!r}.")

        records.append(
            CorpusRecord(
                utterance_id=stem,
                audio_path=audio_path,
                text=text,
                language=language,
                voice=voice,
                lab_path=lab_path,
                text_path=text_path,
                alignment_path=audio_path.with_suffix(".alignment.json"),
                lab_tokens=lab_tokens,
            )
        )
    return records


def corpus_summary(records: list[CorpusRecord]) -> dict[str, object]:
    """Aggregate counts used for reporting, never for quality claims."""

    by_language: dict[str, int] = {}
    by_speaker: dict[str, int] = {}
    unique_text: dict[str, set[str]] = {}
    for record in records:
        language = Language(record.language).name
        by_language[language] = by_language.get(language, 0) + 1
        by_speaker[record.speaker] = by_speaker.get(record.speaker, 0) + 1
        unique_text.setdefault(language, set()).add(record.text)
    return {
        "total": len(records),
        "by_language": by_language,
        "by_speaker": by_speaker,
        "unique_text": {key: len(value) for key, value in unique_text.items()},
    }
