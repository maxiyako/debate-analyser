"""Offline test for the question audit replay (src/eval.py questions-replay)."""

from __future__ import annotations

import json
from pathlib import Path

from click.testing import CliRunner

from src.eval import questions_replay
from src.questions import AskBatch, ClassifiedQuestion, ExtractedAsk, QuestionClassification
from src.report_models import QuestionItem, SpeakerMap, SpeakerMapEntry, SpeakerRole

KRAL, SIM, BLA = "Braňo Král", "Michal Šimečka", "Juraj Blanár"
CORRECTED = (
    "Braňo Král [00:07]: Dobrý deň. prešlo už pár dní. kto z nich už dozrel? vitajte v politike!\n"
    "Michal Šimečka [03:24]: Dobrý deň, tiež ďakujem za pozvanie.\n"
    "Braňo Král [03:25]: pán Šimečka, začnem dnes netradične u vás. nech sa páči, povedzte dôvody.\n"
    "Michal Šimečka [03:41]: Ďakujem pekne. Pán minister sa spreneveril svojej funkcii.\n"
)


def _write(tmp_path: Path) -> tuple[Path, Path]:
    reports, transcripts = tmp_path / "reports", tmp_path / "transcripts"
    reports.mkdir()
    transcripts.mkdir()
    smap = SpeakerMap(status="ok", debate_start="00:07", entries=[
        SpeakerMapEntry(label="Speaker A", name=KRAL, role=SpeakerRole.MODERATOR),
        SpeakerMapEntry(label="Speaker B", name=SIM, role=SpeakerRole.GUEST),
        SpeakerMapEntry(label="Speaker C", name=BLA, role=SpeakerRole.GUEST),
    ])
    stored = QuestionItem(id=1, timestamp="00:07", addressee=SIM, question="kto z nich už dozrel?",
                          kind="challenging", outcome="dodged")
    payload = {"speaker_map": smap.model_dump(mode="json"), "question_audit": [stored.model_dump(mode="json")]}
    (reports / "ep1.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    (transcripts / "ep1.corrected.txt").write_text(CORRECTED, encoding="utf-8")
    return reports, transcripts


def _extract(prompt: str) -> AskBatch:
    return AskBatch(asks=[
        ExtractedAsk(turn_id=1, span="kto z nich už dozrel?", addressee="all", kind="challenging"),
        ExtractedAsk(turn_id=2, span="nech sa páči, povedzte dôvody", addressee=SIM, kind="challenging"),
    ])


def _classify(prompt: str) -> QuestionClassification:
    return QuestionClassification(items=[ClassifiedQuestion(id=1, outcome="answered")])


def test_replay_counts_diff_and_spread(tmp_path: Path) -> None:
    reports, transcripts = _write(tmp_path)
    res = questions_replay("ep1", reports, transcripts, llm=_classify, extract_llm=_extract, batch=25, runs=2)
    assert res["stored_counts"][SIM]["challenging"] == 1
    assert res["stored_counts"][SIM]["dodged"] == 1
    run = res["runs"][0]
    assert run["counts"][SIM] == {"received": 1, "challenging": 1, "interrupted": 0, "dodged": 0, "partial": 0}
    assert [(d["timestamp"], d["stored"] is None, d["replayed"] is None) for d in run["diff"]] == [
        ("00:07", False, True),
        ("03:25", True, False),
    ]
    assert run["items"][0]["source"] == "extract"
    assert res["spread"] == {SIM: 0, BLA: 0}


def test_replay_cli_prints_counts(tmp_path: Path, monkeypatch) -> None:
    import src.questions as q
    from src.eval import cli

    reports, transcripts = _write(tmp_path)
    monkeypatch.setattr(q, "default_question_llm", lambda settings: _classify)
    monkeypatch.setattr(q, "default_extract_llm", lambda settings: _extract)
    out = tmp_path / "replay.json"
    result = CliRunner().invoke(cli, [
        "questions-replay", "--only", "ep1", "--reports", str(reports),
        "--transcripts", str(transcripts), "--out", str(out),
    ])
    assert result.exit_code == 0, result.output
    assert "== ep1" in result.output
    assert "[00:07] Michal Šimečka: challenging/dodged -> absent" in result.output
    assert json.loads(out.read_text(encoding="utf-8"))[0]["episode"] == "ep1"
