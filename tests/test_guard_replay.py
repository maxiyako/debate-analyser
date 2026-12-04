"""Offline test for the attribution guard replay (src/eval.py guard-replay)."""

from __future__ import annotations

import json
from pathlib import Path

from src.eval import guard_originals, guard_replay
from src.report_models import EditResult, EditType, SpeakerMap, SpeakerMapEntry, SpeakerRole, TranscriptEdit

RAW = (
    "Speaker A [00:10]: Vláda zobrala každej rodine 858 eur cez konsolidáciu. "
    "Ja s tým zásadne nesúhlasím a budem hlasovať proti.\n"
    "Speaker B [00:20]: Výživné sme zvýšili zo 40 na 135 eur pre všetky rodiny.\n"
)
SPLIT_NOTE = 'Downgraded False->Unverified (verdikt závisí od opravy prepisu): "Vláda zobrala rodinám 858 eur."'
SOURCE_NOTE = (
    "Downgraded Misleading->Unverified (no verifiable source after removing "
    'fabricated/dead links): "Deficit je 6 %."'
)


def _fact(claim: str, speaker: str, quote: str, verdict: str) -> dict:
    return {"claim": claim, "speaker": speaker, "quote": quote, "verdict": verdict, "sources": ["https://a.sk/x"]}


def _write(tmp_path: Path) -> tuple[Path, Path]:
    reports, transcripts = tmp_path / "reports", tmp_path / "transcripts"
    reports.mkdir()
    transcripts.mkdir()
    smap = SpeakerMap(
        status="ok",
        entries=[
            SpeakerMapEntry(label="Speaker A", name="Erik Tomáš", role=SpeakerRole.GUEST),
            SpeakerMapEntry(label="Speaker B", name="Marián Viskupič", role=SpeakerRole.GUEST),
        ],
    )
    payload = {
        "facts": [
            _fact("Vláda zobrala rodinám 858 eur.", "Erik Tomáš",
                  "Vláda zobrala každej rodine 858 eur cez konsolidáciu", "Unverified"),
            _fact("Výživné vzrástlo na 135 eur.", "Erik Tomáš",
                  "Výživné sme zvýšili zo 40 na 135 eur", "True"),
            _fact("Deficit je 6 %.", "Erik Tomáš",
                  "Vláda zobrala každej rodine 858 eur cez konsolidáciu", "Unverified"),
        ],
        "critic_notes": [SPLIT_NOTE, SOURCE_NOTE],
        "speaker_map": smap.model_dump(mode="json"),
    }
    (reports / "ep1.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    (transcripts / "ep1.txt").write_text(RAW, encoding="utf-8")
    log = [
        EditResult(
            id=0,
            edit=TranscriptEdit(line_no=0, type=EditType.SPLIT_TURN, before="Ja s tým", new_speaker="Marián Viskupič"),
            applied=True,
            rule="",
        )
    ]
    (transcripts / "ep1.corrections.json").write_text(
        json.dumps([r.model_dump(mode="json") for r in log], ensure_ascii=False), encoding="utf-8"
    )
    return reports, transcripts


def test_guard_originals_reads_only_attribution_downgrades() -> None:
    assert guard_originals([SPLIT_NOTE, SOURCE_NOTE]) == {"Vláda zobrala rodinám 858 eur.": "False"}


def test_guard_replay_restores_split_downgrade_and_lists_true_downgrades(tmp_path: Path) -> None:
    reports, transcripts = _write(tmp_path)
    result = guard_replay("ep1", reports, transcripts)
    assert result["transcript_matches"] is None
    changes = {c["index"]: c for c in result["changes"]}
    assert set(changes) == {0, 1}
    assert (changes[0]["stored"], changes[0]["replayed"]) == ("Unverified", "False")
    assert (changes[1]["stored"], changes[1]["replayed"]) == ("True", "Unverified")
    assert "priradenie" in changes[1]["reason"]
    assert [t["index"] for t in result["true_downgrades"]] == [1]
    assert result["edit_downgrades"] == []
