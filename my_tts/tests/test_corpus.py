"""Corpus adapter tests: real-export parsing plus explicit rejection cases."""

from __future__ import annotations

from pathlib import Path

import pytest

from my_tts.data.corpus import (
    CorpusError,
    build_corpus,
    corpus_summary,
    read_duration_table,
    read_label_tokens,
    read_metadata_csv,
    read_train_list,
)
from my_tts.interfaces import Language

SAMPLES = Path("F:/LTTS/tts_samples")
ZH_DIR = SAMPLES / "dataset_v3"
EN_DIR = SAMPLES / "dataset_en_v1"

# Tests that need the on-disk corpus skip cleanly elsewhere instead of failing.
needs_corpus = pytest.mark.skipif(
    not ZH_DIR.is_dir(),
    reason="tts_samples corpus is not present on this machine.",
)


def write_file(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def make_export(root: Path, *, text: str = "你好", lab: str = "你 好") -> Path:
    """Create a minimal valid export with one utterance."""

    audio = root / "wavs" / "spk_f_0001.wav"
    audio.parent.mkdir(parents=True, exist_ok=True)
    audio.write_bytes(b"RIFF")  # content is irrelevant to the parser
    write_file(audio.with_suffix(".lab"), lab)
    write_file(audio.with_suffix(".txt"), text)
    write_file(root / "metadata.csv", f"spk_f_0001|{text}|{text}\n")
    write_file(root / "durations.txt", f"name|voice|duration|text\nspk_f_0001|zh-CN|1.5|{text}\n")
    return write_file(
        root / "list" / "train.list",
        f"{audio}|zh-CN-XiaoxiaoNeural|ZH|{text}\n",
    )


# --------------------------------------------------------------------- parsing
def test_read_train_list_parses_four_fields(tmp_path: Path) -> None:
    list_path = write_file(
        tmp_path / "train.list",
        "a.wav|voice1|ZH|中文\nb.wav|voice2|EN|english\n",
    )

    rows = read_train_list(list_path)

    assert [(row[1], row[2], row[3]) for row in rows] == [
        ("voice1", Language.ZH, "中文"),
        ("voice2", Language.EN, "english"),
    ]


def test_read_train_list_rejects_bad_language_token(tmp_path: Path) -> None:
    list_path = write_file(tmp_path / "train.list", "a.wav|v|JP|text\n")

    with pytest.raises(CorpusError, match="unsupported language"):
        read_train_list(list_path)


def test_read_train_list_rejects_wrong_field_count(tmp_path: Path) -> None:
    list_path = write_file(tmp_path / "train.list", "a.wav|v|ZH\n")

    with pytest.raises(CorpusError, match="expects 4 pipe-separated"):
        read_train_list(list_path)


def test_read_label_tokens_splits_on_whitespace(tmp_path: Path) -> None:
    lab = write_file(tmp_path / "x.lab", "你 好\n")

    assert read_label_tokens(lab) == ("你", "好")


def test_read_label_tokens_rejects_empty(tmp_path: Path) -> None:
    lab = write_file(tmp_path / "x.lab", "   \n")

    with pytest.raises(CorpusError, match="empty"):
        read_label_tokens(lab)


def test_read_metadata_csv_keeps_both_columns(tmp_path: Path) -> None:
    csv_path = write_file(tmp_path / "metadata.csv", "id1|原句|原句\n")

    assert read_metadata_csv(csv_path) == {"id1": ("原句", "原句")}


def test_read_metadata_csv_rejects_duplicate_id(tmp_path: Path) -> None:
    csv_path = write_file(tmp_path / "metadata.csv", "id1|a|a\nid1|b|b\n")

    with pytest.raises(CorpusError, match="duplicates id"):
        read_metadata_csv(csv_path)


def test_read_duration_table_requires_exact_header(tmp_path: Path) -> None:
    path = write_file(tmp_path / "durations.txt", "name|dur\na|1.0\n")

    with pytest.raises(CorpusError, match="header must be"):
        read_duration_table(path)


def test_read_duration_table_rejects_non_numeric(tmp_path: Path) -> None:
    path = write_file(tmp_path / "durations.txt", "name|voice|duration|text\na|v|abc|t\n")

    with pytest.raises(CorpusError, match="non-numeric duration"):
        read_duration_table(path)


# -------------------------------------------------------------------- building
def test_build_corpus_accepts_minimal_valid_export(tmp_path: Path) -> None:
    list_path = make_export(tmp_path)

    records = build_corpus(
        list_path,
        metadata_csv=tmp_path / "metadata.csv",
        durations_path=tmp_path / "durations.txt",
    )

    assert len(records) == 1
    record = records[0]
    assert record.utterance_id == "spk_f_0001"
    assert record.speaker == "spk_f"
    assert record.language is Language.ZH
    # Lab tokens are characters, not phonemes; they are only for auditing.
    assert record.phonemized_text == "你 好"
    assert record.alignment_path.name == "spk_f_0001.alignment.json"
    assert record.to_tts_record().utterance_id == record.utterance_id


def test_build_corpus_rejects_missing_audio(tmp_path: Path) -> None:
    list_path = write_file(tmp_path / "list" / "train.list", "ghost.wav|v|ZH|text\n")

    with pytest.raises(CorpusError, match="Missing audio file"):
        build_corpus(list_path)


def test_build_corpus_rejects_lab_text_mismatch(tmp_path: Path) -> None:
    list_path = make_export(tmp_path, text="你好", lab="你 们")

    with pytest.raises(CorpusError, match="Label/text mismatch"):
        build_corpus(list_path)


def test_build_corpus_rejects_missing_lab_when_required(tmp_path: Path) -> None:
    list_path = make_export(tmp_path)
    list_path.parent.parent.joinpath("wavs", "spk_f_0001.lab").unlink()

    with pytest.raises(CorpusError, match="Missing label file"):
        build_corpus(list_path, require_lab=True)


def test_build_corpus_allows_missing_lab_by_default(tmp_path: Path) -> None:
    list_path = make_export(tmp_path)
    list_path.parent.parent.joinpath("wavs", "spk_f_0001.lab").unlink()

    records = build_corpus(list_path)

    # The export on disk ships only .wav + .txt, so .lab is an optional extra.
    assert records[0].lab_tokens == ()


def test_build_corpus_rejects_duplicate_utterance_id(tmp_path: Path) -> None:
    audio = tmp_path / "wavs" / "a.wav"
    audio.parent.mkdir(parents=True)
    audio.write_bytes(b"RIFF")
    write_file(audio.with_suffix(".lab"), "你")
    list_path = write_file(
        tmp_path / "list" / "train.list",
        f"{audio}|v|ZH|你\n{audio}|v|ZH|你\n",
    )

    with pytest.raises(CorpusError, match="Duplicate utterance id"):
        build_corpus(list_path)


def test_build_corpus_rejects_metadata_mismatch(tmp_path: Path) -> None:
    list_path = make_export(tmp_path)
    write_file(tmp_path / "metadata.csv", "spk_f_0001|别的句子|别的句子\n")

    with pytest.raises(CorpusError, match="Metadata text disagrees"):
        build_corpus(list_path, metadata_csv=tmp_path / "metadata.csv")


def test_build_corpus_ignores_unlisted_wavs(tmp_path: Path) -> None:
    list_path = make_export(tmp_path)
    stray = tmp_path / "wavs" / "stray_0001.wav"
    stray.write_bytes(b"RIFF")

    records = build_corpus(list_path)

    # train.list is authoritative; stray files cannot leak into training.
    assert [record.utterance_id for record in records] == ["spk_f_0001"]


# -------------------------------------------------------------- real corpus
@needs_corpus
def test_real_chinese_export_builds_all_records() -> None:
    records = build_corpus(
        ZH_DIR / "list" / "train.list",
        metadata_csv=ZH_DIR / "metadata.csv",
        durations_path=ZH_DIR / "durations.txt",
    )

    assert len(records) == 698
    summary = corpus_summary(records)
    assert summary["total"] == 698
    assert summary["by_language"] == {"ZH": 698}
    assert summary["unique_text"] == {"ZH": 122}
    assert all(record.language is Language.ZH for record in records)


@needs_corpus
def test_real_english_export_builds_all_records() -> None:
    records = build_corpus(
        EN_DIR / "list" / "train.list",
        metadata_csv=EN_DIR / "metadata.csv",
        durations_path=EN_DIR / "durations.txt",
    )

    assert len(records) == 891
    summary = corpus_summary(records)
    assert summary["by_language"] == {"EN": 891}
    assert summary["unique_text"] == {"EN": 152}


@needs_corpus
def test_real_records_alignment_state_is_reported_honestly() -> None:
    """Alignment coverage is reported, and the known gap stays bounded.

    ``build_corpus`` derives ``alignment_path`` as a *destination*; it does not
    create the file.  The corpus is currently aligned except for six utterances
    (the ``0068`` slice of each Chinese voice), whose audio is healthy but which
    the aligner run never emitted.  A silently growing gap is the danger, so the
    unaligned set is pinned by name rather than a bare count: any new missing
    record - or a record that comes back - makes this fail and forces a look.
    """

    records = build_corpus(ZH_DIR / "list" / "train.list")
    unaligned = sorted(
        record.utterance_id for record in records if not record.alignment_path.is_file()
    )

    assert unaligned == [
        "xiaoxiao_f_0068",
        "xiaoyi_f_0068",
        "yunjian_m_0068",
        "yunxi_m_0068",
        "yunxia_m_0068",
        "yunyang_m_0068",
    ]
