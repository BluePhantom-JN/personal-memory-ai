"""Kaggle subset selection and staging, with synthetic files only."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.ingestion import subset_selector
from app.ingestion.subset_selector import load_calls, main, select_mixed

MB = 1_000_000


@pytest.fixture()
def calls_dir(tmp_path: Path) -> dict[str, Path]:
    """24 short calls over 12 months, 2 long ones, 1 flagged long one, and files to ignore."""
    source, raw = tmp_path / "wavs" / "0099999", tmp_path / "mp3" / "0099999"
    source.mkdir(parents=True)
    raw.mkdir(parents=True)
    quality = []

    def _add(stamp: str, seconds: float, flags=(), mp3_size=1000, wav_size=2 * MB) -> None:
        stem = f"call_{stamp}"
        (source / f"{stem}.wav").write_bytes(b"w" * wav_size)
        (raw / f"{stem}.mp3").write_bytes(b"m" * mp3_size)
        quality.append(
            {"path": f"x/0099999/{stem}.wav", "duration_sec": seconds, "flags": list(flags)}
        )

    for month in range(1, 13):
        _add(f"2022{month:02d}01100000", 90, wav_size=10)
        _add(f"2022{month:02d}02100000", 120, wav_size=10)
    _add("20230101100000", 900)
    _add("20230102100000", 1800)
    _add("20230103100000", 1800, flags=("very_quiet",))
    _add("20230104100000", 100, flags=("high_clipping",))  # flagged
    _add("20230105100000", 300, mp3_size=MB)  # MP3 too large
    _add("20230106100000", 20, wav_size=10)  # shorter than a minute
    (source / "backup.zip").write_bytes(b"zip")
    (source / "nested.wav").mkdir()
    # The same file name in another folder has other measurements.
    quality.append({"path": "x/other/call_20230106100000.wav", "duration_sec": 5000, "flags": []})
    path = tmp_path / "audio_quality.json"
    path.write_text(json.dumps(quality), encoding="utf-8")
    return {"source": source, "raw": raw, "quality": path, "out": tmp_path / "upload"}


def _args(dirs: dict[str, Path], mode: str, *extra: str) -> list[str]:
    return [
        "--persona", "sister", "--mode", mode, "--source-dir", str(dirs["source"]),
        "--raw-mp3-dir", str(dirs["raw"]), "--quality", str(dirs["quality"]),
        "--out-dir", str(dirs["out"]), *extra,
    ]  # fmt: skip


def test_all_mode_links_every_wav_and_ignores_other_files(calls_dir, capsys):
    main(_args(calls_dir, "all"))
    summary = json.loads(capsys.readouterr().out)
    assert summary["total"]["files"] == 30 and summary["flagged_files"] == 2
    staged = sorted(calls_dir["out"].glob("*.wav"))
    assert len(staged) == 30
    assert staged[0].samefile(calls_dir["source"] / staged[0].name)  # hardlink, no extra space
    assert json.loads((calls_dir["out"] / "persona.json").read_text()) == {"persona": "sister"}
    assert "call_" not in json.dumps(summary)
    assert "call_" not in (calls_dir["out"] / "selection_summary.json").read_text()


def test_mixed_mode_takes_long_calls_and_spreads_small_ones(calls_dir):
    calls = load_calls(calls_dir["source"], calls_dir["quality"], calls_dir["raw"])
    picked = select_mixed(calls, diverse_count=12)
    assert [c.duration_sec for name, c in picked if name == "long"] == [900, 1800]
    diverse = [c for name, c in picked if name == "diverse"]
    assert len({c.month for c in diverse}) == 12  # one from every month
    assert picked == select_mixed(calls, diverse_count=12)
    assert picked != select_mixed(calls, diverse_count=12, seed=7)

    # Flagged calls, big MP3s, and calls under a minute are never picked, even when short of files.
    everything = select_mixed(calls, diverse_count=100, include_short_wav=5)
    assert sum(name == "diverse" for name, _ in everything) == 24
    assert [c.duration_sec for name, c in everything if name == "short_wav"] == [20]


def test_rerun_needs_overwrite_and_never_touches_the_source(calls_dir, capsys):
    main(_args(calls_dir, "mixed", "--diverse-count", "10", "--part-size-gb", "0.003"))
    assert json.loads(capsys.readouterr().out)["parts"] == 2
    assert len(list(calls_dir["out"].glob("part_*/persona.json"))) == 2
    with pytest.raises(SystemExit):
        main(_args(calls_dir, "mixed", "--diverse-count", "4"))
    main(_args(calls_dir, "mixed", "--diverse-count", "4", "--link-mode", "copy", "--overwrite"))
    staged = list(calls_dir["out"].rglob("*.wav"))
    assert len(staged) == 6
    assert not staged[0].samefile(calls_dir["source"] / staged[0].name)
    assert len(list(calls_dir["out"].rglob("persona.json"))) == 1
    assert sum(p.is_file() for p in calls_dir["source"].glob("*.wav")) == 30


def test_refuses_unsafe_or_incomplete_input(calls_dir, tmp_path, capsys):
    calls_dir["out"].mkdir()
    (calls_dir["out"] / "someone_elses.wav").write_bytes(b"x")
    with pytest.raises(SystemExit):
        main(_args(calls_dir, "all", "--overwrite"))
    assert (calls_dir["out"] / "someone_elses.wav").exists()

    for out in (calls_dir["source"], calls_dir["source"] / "sub", tmp_path / "data" / "raw" / "x"):
        with pytest.raises(SystemExit):
            main(_args({**calls_dir, "out": out}, "all"))
    calls_dir["quality"].write_text("[]", encoding="utf-8")
    with pytest.raises(SystemExit):
        main(_args(calls_dir, "all"))
    assert "missing from" in capsys.readouterr().err
    assert subset_selector.MARKER not in {p.name for p in calls_dir["source"].iterdir()}
