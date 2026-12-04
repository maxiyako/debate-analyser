"""Unit tests for deterministic fair-play scoring (src/scoring.py)."""

from __future__ import annotations

from src.agents import (
    AnalysisReport,
    BehavioralAnalysis,
    Severity,
    SpeakerTactics,
    Verdict,
    VerifiedFact,
)
from src.report_models import (
    ClaimFunnel,
    QuestionItem,
    QuestionKind,
    QuestionOutcome,
    SpeakerMap,
    SpeakerMapEntry,
    SpeakerRole,
)
from src.scoring import (
    OverlapEntry,
    apply_deterministic_moderator_metrics,
    debate_lines,
    overlap_entries,
    score_report,
    transcript_speaker_stats,
)
from src.transcript_lines import parse_lines


def _report(
    speakers: list[SpeakerTactics | str], facts: list[VerifiedFact] | None = None
) -> AnalysisReport:
    rows = [
        s if isinstance(s, SpeakerTactics) else SpeakerTactics(speaker=s)
        for s in speakers
    ]
    return AnalysisReport(
        behavioral_analysis=BehavioralAnalysis(speakers=rows),
        facts=facts or [],
    )


def _row(verdict, name: str):
    for r in verdict.scoreboard:
        if r.speaker == name:
            return r
    raise AssertionError(f"{name} not in scoreboard")


def _discipline(row, name: str):
    for d in row.disciplines:
        if d.discipline == name:
            return d
    raise AssertionError(f"discipline {name} missing")


def _fact(speaker: str, verdict: Verdict, severity=None, sources=None) -> VerifiedFact:
    return VerifiedFact(
        claim="c", speaker=speaker, quote="q",
        verdict=verdict, severity=severity, sources=sources or [],
    )


def test_unverified_is_not_penalized() -> None:
    facts = [_fact("Andrej Danko", Verdict.UNVERIFIED)]
    verdict = score_report(_report(["Andrej Danko", "Jan Novak"], facts))
    assert _row(verdict, "Andrej Danko").score == _row(verdict, "Jan Novak").score
    assert _discipline(_row(verdict, "Andrej Danko"), "truthfulness").score is None
    assert _row(verdict, "Andrej Danko").unverified_count == 1


def test_contested_is_not_penalized() -> None:
    facts = [_fact("Andrej Danko", Verdict.CONTESTED, sources=["https://nrsr.sk/x"])]
    verdict = score_report(_report(["Andrej Danko", "Jan Novak"], facts))
    assert _row(verdict, "Andrej Danko").score == _row(verdict, "Jan Novak").score
    assert _row(verdict, "Andrej Danko").contested_count == 1


def test_false_claim_lowers_truthfulness() -> None:
    facts = [
        _fact("Andrej Danko", Verdict.FALSE, Severity.MATERIAL, ["https://nrsr.sk/x"]),
        _fact("Jan Novak", Verdict.TRUE),
    ]
    verdict = score_report(_report(["Andrej Danko", "Jan Novak"], facts))
    danko = _discipline(_row(verdict, "Andrej Danko"), "truthfulness")
    novak = _discipline(_row(verdict, "Jan Novak"), "truthfulness")
    assert danko.score < novak.score < 100.0
    assert verdict.discipline_winners["truthfulness"] == "Jan Novak"
    assert _row(verdict, "Andrej Danko").score < _row(verdict, "Jan Novak").score


def test_truthfulness_is_rate_not_count() -> None:
    # 1 false of 5 checked beats 1 false of 1 checked — accuracy per claim.
    facts = [
        _fact("A", Verdict.FALSE, Severity.MATERIAL, ["https://nrsr.sk/x"]),
        *[_fact("A", Verdict.TRUE) for _ in range(4)],
        _fact("B", Verdict.FALSE, Severity.MATERIAL, ["https://nrsr.sk/x"]),
    ]
    verdict = score_report(_report(["A", "B"], facts))
    a = _discipline(_row(verdict, "A"), "truthfulness")
    b = _discipline(_row(verdict, "B"), "truthfulness")
    assert a.score > b.score


def test_behavioral_fouls_normalized_per_words() -> None:
    # Same 2 manipulations; A spoke 4x more words than B -> A scores higher.
    transcript = "\n".join(
        [*["A [00:01]: " + "slovo " * 600] * 4, "B [00:05]: " + "slovo " * 600]
    )
    speakers = [
        SpeakerTactics(speaker="A", manipulation=["m1", "m2"]),
        SpeakerTactics(speaker="B", manipulation=["m1", "m2"]),
    ]
    verdict = score_report(_report(speakers), transcript=transcript)
    a = _discipline(_row(verdict, "A"), "manipulation")
    b = _discipline(_row(verdict, "B"), "manipulation")
    assert a.score > b.score


def test_surname_only_fact_speaker_still_penalized() -> None:
    fact = _fact("Danko", Verdict.FALSE, Severity.MATERIAL, ["https://nrsr.sk/x"])
    # Transcript given so both speakers have manipulation data (no 1000-word
    # default any more); otherwise the comparison mixes discipline sets.
    transcript = (
        "Andrej Danko [00:01]: " + "slovo " * 600 + "\n"
        "Jan Novak [00:05]: " + "slovo " * 600 + "\n"
    )
    verdict = score_report(
        _report(["Andrej Danko", "Jan Novak"], [fact]), transcript=transcript
    )
    assert _row(verdict, "Andrej Danko").false_count == 1
    assert _row(verdict, "Andrej Danko").score < _row(verdict, "Jan Novak").score


def test_speaker_label_style_does_not_over_merge() -> None:
    fact = _fact("Speaker B", Verdict.FALSE, Severity.MATERIAL, ["https://nrsr.sk/x"])
    verdict = score_report(_report(["Speaker A"], [fact]))
    assert _row(verdict, "Speaker A").false_count == 0
    assert _discipline(_row(verdict, "Speaker A"), "truthfulness").score is None


def test_transcript_speaker_stats_words_and_interruptions() -> None:
    transcript = (
        "Moderator [00:00]: Dobrý večer, vitajte v diskusii.\n"
        "A [00:05]: Chcem povedať, že rozpočet\n"
        "B [00:08]: To nie je pravda!\n"
        "A [00:10]: Nechajte ma dohovoriť.\n"
    )
    stats = transcript_speaker_stats(transcript)
    key_a = "a"
    assert stats[key_a].words == 4 + 3
    assert stats["b"].interruptions_caused == 1
    assert stats["b"].floor_takeovers == 0


def test_single_true_claim_is_not_perfect_truthfulness() -> None:
    facts = [_fact("A", Verdict.TRUE), _fact("B", Verdict.TRUE)]
    verdict = score_report(_report(["A", "B"], facts))
    score = _discipline(_row(verdict, "A"), "truthfulness").score
    assert score is not None and score < 95


def test_moderator_cannot_win() -> None:
    speakers = [
        SpeakerTactics(speaker="Moderátor", civility={"score": 10}),
        SpeakerTactics(speaker="Martin Dubéci", civility={"score": 6}),
        SpeakerTactics(speaker="Andrej Danko", civility={"score": 1}),
    ]
    transcript = (
        "Moderátor [00:00]: " + "slovo " * 100 + "\n"
        "Martin Dubéci [00:10]: " + "slovo " * 600 + "\n"
        "Andrej Danko [00:20]: " + "slovo " * 600 + "\n"
    )
    verdict = score_report(_report(speakers), transcript=transcript)
    names = [r.speaker for r in verdict.scoreboard]
    assert "Moderátor" not in names
    assert verdict.winner == "Martin Dubéci"


def test_named_moderator_from_the_map_is_not_a_contestant() -> None:
    # The regex only knows the default label 'Moderátor'; with --moderator the
    # real name must still be excluded, or the moderator can win the debate.
    report = _report(
        [
            SpeakerTactics(speaker="Zuzana Kovačič Hanzelová", civility={"score": 10}),
            SpeakerTactics(speaker="Erik Tomáš", civility={"score": 6}),
            SpeakerTactics(speaker="Marián Viskupič", civility={"score": 5}),
        ]
    )
    report.speaker_map = SpeakerMap(
        status="ok",
        source="cli",
        entries=[
            SpeakerMapEntry(
                label="A", name="Zuzana Kovačič Hanzelová", role=SpeakerRole.MODERATOR
            ),
            SpeakerMapEntry(label="H", name="Erik Tomáš", role=SpeakerRole.GUEST),
            SpeakerMapEntry(label="D", name="Marián Viskupič", role=SpeakerRole.GUEST),
        ],
    )
    transcript = (
        "Zuzana Kovačič Hanzelová [00:00]: " + "slovo " * 900 + "\n"
        "Erik Tomáš [00:10]: " + "slovo " * 600 + "\n"
        "Marián Viskupič [00:20]: " + "slovo " * 400 + "\n"
    )
    verdict = score_report(report, transcript=transcript)
    assert "Zuzana Kovačič Hanzelová" not in [r.speaker for r in verdict.scoreboard]
    assert verdict.winner != "Zuzana Kovačič Hanzelová"
    assert _row(verdict, "Erik Tomáš").word_share_percent == 60.0
    assert sum(r.word_share_percent for r in verdict.scoreboard) == 100.0


def test_tied_discipline_has_no_winner() -> None:
    # Both clean: manipulation is 100 for each. Naming one winner was an artifact
    # of max() following overall scoreboard order.
    transcript = "A [00:01]: " + "slovo " * 600 + "\nB [00:05]: " + "slovo " * 600 + "\n"
    verdict = score_report(_report(["A", "B"]), transcript=transcript)
    assert _discipline(_row(verdict, "A"), "manipulation").score == 100.0
    assert "manipulation" not in verdict.discipline_winners
    assert verdict.winner == ""
    assert verdict.margin == 0.0


def test_close_scores_are_not_a_win() -> None:
    # Civility 6 vs 5 is a 10-point discipline gap but under 5 final points
    # once clean manipulation (100 each) is weighed in. Not a debate winner.
    transcript = "A [00:01]: " + "slovo " * 1000 + "\nB [00:05]: " + "slovo " * 1000 + "\n"
    speakers = [
        SpeakerTactics(speaker="A", civility={"score": 6}),
        SpeakerTactics(speaker="B", civility={"score": 5}),
    ]
    verdict = score_report(_report(speakers), transcript=transcript)
    assert verdict.margin is not None and verdict.margin < 5
    assert verdict.winner == ""


def test_central_false_claim_hurts_more_than_trivia() -> None:
    facts = [
        VerifiedFact(
            claim="central", speaker="A", quote="q",
            verdict=Verdict.FALSE, severity=Severity.MATERIAL,
            sources=["https://nrsr.sk/x"], salience=5,
        ),
        VerifiedFact(
            claim="trivia", speaker="B", quote="q",
            verdict=Verdict.FALSE, severity=Severity.MATERIAL,
            sources=["https://nrsr.sk/x"], salience=1,
        ),
    ]
    verdict = score_report(_report(["A", "B"], facts))
    a = _discipline(_row(verdict, "A"), "truthfulness").score
    b = _discipline(_row(verdict, "B"), "truthfulness").score
    assert a is not None and b is not None and a < b


def test_evidence_and_details_present_in_disciplines() -> None:
    facts = [
        _fact("A", Verdict.FALSE, Severity.FABRICATION, ["https://nrsr.sk/x"]),
    ]
    speakers = [SpeakerTactics(speaker="A", manipulation=["strach: 'citát'"])]
    verdict = score_report(_report(speakers, facts))
    row = _row(verdict, "A")
    truth = _discipline(row, "truthfulness")
    manip = _discipline(row, "manipulation")
    assert truth.evidence and "False" in truth.evidence[0]
    assert manip.evidence == ["strach: 'citát'"]
    assert "nepravda: 1" in truth.detail
    assert verdict.method_notes


def test_stats_ignore_markers_and_count_turn_types() -> None:
    transcript = (
        "M [00:00]: Otázka?\n"
        "A [00:05]: (cez seba) " + "slovo " * 20 + "\n"
        "M [00:10]: Áno.\n"
        "A [00:12]: Nie nie nie.\n"
    )
    stats = transcript_speaker_stats(transcript)
    assert stats["a"].words == 23
    assert stats["a"].turns == 2
    assert stats["a"].substantive_turns == 1
    assert stats["a"].interjections == 1
    assert stats["m"].interjections == 2


def test_stats_skip_lines_before_debate_start() -> None:
    transcript = "A [00:10]: zostrih slová\nA [02:00]: jedna dva tri\n"
    assert transcript_speaker_stats(transcript, debate_start="01:58")["a"].words == 3


def test_unmatched_transcript_is_degraded_not_assumed_1000() -> None:
    transcript = (
        "Speaker H [02:00]: " + "slovo " * 50 + "\n"
        "Speaker D [02:10]: " + "slovo " * 50 + "\n"
    )
    speakers = [
        SpeakerTactics(speaker="Erik Tomáš", manipulation=["m"], civility={"score": 9}),
        SpeakerTactics(speaker="Marián Viskupič", civility={"score": 2}),
    ]
    verdict = score_report(_report(speakers), transcript=transcript)
    assert verdict.scoring_status == "degraded"
    assert verdict.winner == ""
    row = _row(verdict, "Erik Tomáš")
    assert row.words == 0
    assert _discipline(row, "manipulation").score is None
    assert "manipulation" not in verdict.discipline_winners
    assert verdict.discipline_winners["civility"] == "Erik Tomáš"
    assert not any("1000 words" in n for n in verdict.method_notes)


def test_partial_speaker_map_is_degraded() -> None:
    report = _report(["A", "B"])
    report.speaker_map = SpeakerMap(status="partial", source="heuristic")
    transcript = "A [00:01]: " + "slovo " * 600 + "\nB [00:05]: " + "slovo " * 600 + "\n"
    assert score_report(report, transcript=transcript).scoring_status == "degraded"


def test_manipulation_rate_is_reproducible_from_fields() -> None:
    transcript = "A [00:01]: " + "slovo " * 2000 + "\n"
    speakers = [SpeakerTactics(speaker="A", manipulation=["m1", "m2"], logical_fallacies=["f"])]
    verdict = score_report(_report(speakers), transcript=transcript)
    d = _discipline(_row(verdict, "A"), "manipulation")
    assert d.inputs == {"manipulation": 2, "fallacies": 1}
    assert d.weights == {"manipulation": 8.0, "fallacies": 6.0}
    assert d.penalty_points == 22.0
    assert d.normalization_words == 2000
    assert d.rate_per_1000 == 11.0
    assert d.score == 89.0
    assert verdict.scoring_status == "ok"


def test_word_share_among_guests_and_turns() -> None:
    transcript = (
        "Moderátor [00:00]: " + "a " * 100 + "\n"
        "A [00:10]: " + "b " * 300 + "\n"
        "B [00:20]: " + "c " * 100 + "\n"
    )
    verdict = score_report(_report(["Moderátor", "A", "B"]), transcript=transcript)
    a = _row(verdict, "A")
    assert a.words == 300
    assert a.word_share_percent == 75.0
    assert a.transcript_share_percent == 60.0
    assert (a.turns, a.substantive_turns) == (1, 1)
    assert sum(r.word_share_percent for r in verdict.scoreboard) == 100.0


def _q(i: int, outcome, kind=QuestionKind.CHALLENGING) -> QuestionItem:
    return QuestionItem(id=i, timestamp="01:00", addressee="A", question=f"otázka {i}?",
                        kind=kind, outcome=outcome, reason="r")


def test_responsiveness_per_challenging_question() -> None:
    report = _report(["A"])
    report.question_audit = [
        _q(1, QuestionOutcome.INTERRUPTED),
        _q(2, QuestionOutcome.DODGED), _q(3, QuestionOutcome.DODGED),
        _q(4, QuestionOutcome.PARTIAL),
        *[_q(i, QuestionOutcome.ANSWERED) for i in range(5, 9)],
        _q(9, None, QuestionKind.OPEN),
    ]
    verdict = score_report(report, transcript="A [00:01]: " + "slovo " * 600 + "\n")
    row = _row(verdict, "A")
    d = _discipline(row, "responsiveness")
    assert d.inputs == {"challenging": 8, "interrupted": 1, "dodged": 2, "partial": 1}
    assert d.rate == 0.311
    assert d.score == 68.9  # 100 * (1 - 0.311), from the published rate
    assert (row.questions_received, row.challenging_questions, row.questions_dodged) == (9, 8, 2)
    assert "2x vyhýbanie sa otázke" in row.badges
    assert len(d.evidence) == 3


def test_responsiveness_none_without_challenging_questions() -> None:
    report = _report(["A"])
    report.question_audit = [_q(1, None, QuestionKind.OPEN)]
    verdict = score_report(report, transcript="A [00:01]: " + "slovo " * 600 + "\n")
    assert _discipline(_row(verdict, "A"), "responsiveness").score is None


def test_responsiveness_none_when_audit_is_empty() -> None:
    # Task 8: an empty audit means "no data" (LLM failed), not perfect answers.
    verdict = score_report(
        _report(["A"]), transcript="A [00:01]: " + "slovo " * 600 + "\n"
    )
    d = _discipline(_row(verdict, "A"), "responsiveness")
    assert d.score is None and d.rate is None


def test_claim_funnel_is_copied_and_refreshed() -> None:
    report = _report(["A"], [_fact("A", Verdict.TRUE)])
    report.claim_funnel = [ClaimFunnel(speaker="A", extracted=5, selected_for_check=3, final_facts=1)]
    verdict = score_report(report, transcript="A [00:01]: " + "slovo " * 600 + "\n")
    row = _row(verdict, "A")
    assert (row.claims_extracted, row.claims_selected, row.checked_claims) == (5, 3, 1)
    assert report.claim_funnel[0].checked == 1
    assert "z 3 vybraných (extrahovaných 5)" in _discipline(row, "truthfulness").detail


def test_moderator_time_distribution_uses_names_turns_and_start() -> None:
    report = _report(["Erik Tomáš"])
    report.speaker_map = SpeakerMap(status="ok", source="cli", debate_start="01:00")
    transcript = (
        "Záznam [00:10]: " + "x " * 50 + "\n"
        "Moderátor [01:00]: Otázka?\n"
        "Erik Tomáš [01:05]: " + "y " * 20 + "\n"
        "Moderátor [01:30]: Ďalej?\n"
    )
    apply_deterministic_moderator_metrics(report, transcript)
    dist = {t.speaker: t for t in report.moderator_audit.equal_time_distribution}
    assert "Záznam" not in dist
    assert dist["Moderátor"].turns == 2
    assert dist["Erik Tomáš"].approximate_share_percent == 90.9


def test_no_transcript_suppresses_winner_like_degraded() -> None:
    speakers = [
        SpeakerTactics(speaker="A", manipulation=["m"], civility={"score": 9}),
        SpeakerTactics(speaker="B", civility={"score": 1}),
    ]
    verdict = score_report(_report(speakers))
    assert verdict.scoring_status == "no_transcript"
    assert verdict.winner == ""
    assert "manipulation" not in verdict.discipline_winners
    assert "responsiveness" not in verdict.discipline_winners
    assert verdict.discipline_winners["civility"] == "A"
    assert any("could not be counted" in n for n in verdict.method_notes)
    assert _discipline(_row(verdict, "A"), "manipulation").score is None


def test_red_flag_suppressed_when_speaker_map_not_ok() -> None:
    report = _report([SpeakerTactics(speaker="A", manipulation=["m1", "m2"]), "B"])
    report.speaker_map = SpeakerMap(status="partial", source="heuristic")
    transcript = "A [00:01]: " + "slovo " * 600 + "\nB [00:05]: " + "slovo " * 600 + "\n"
    verdict = score_report(report, transcript=transcript)
    assert verdict.scoring_status == "degraded"
    assert verdict.red_flag_speaker == ""


def test_red_flag_kept_when_degraded_only_by_unmatched_words() -> None:
    report = _report([SpeakerTactics(speaker="A", manipulation=["m1", "m2"]), "B", "C"])
    report.speaker_map = SpeakerMap(status="ok", source="cli")
    transcript = "A [00:01]: " + "slovo " * 600 + "\nB [00:05]: " + "slovo " * 600 + "\n"
    verdict = score_report(report, transcript=transcript)
    assert verdict.scoring_status == "degraded"
    assert verdict.red_flag_speaker == "A"


def test_red_flag_not_named_when_no_words_matched() -> None:
    # 620752: the map was fine but no transcript words matched any row, so the
    # named speaker was a guess about an identity that matched nothing.
    report = _report(
        [SpeakerTactics(speaker="Erik Tomáš", manipulation=["m1", "m2"]), "Marián Viskupič"]
    )
    report.speaker_map = SpeakerMap(status="ok", source="cli")
    transcript = (
        "Speaker H [02:00]: " + "slovo " * 600 + "\n"
        "Speaker D [02:10]: " + "slovo " * 600 + "\n"
    )
    verdict = score_report(report, transcript=transcript)
    assert verdict.scoring_status == "degraded"
    assert all(r.words == 0 for r in verdict.scoreboard)
    assert verdict.red_flag_speaker == ""


def test_published_scores_match_published_rates() -> None:
    # 8 points / 700 words -> unrounded rate 11.428571...
    transcript = "A [00:01]: " + "slovo " * 700 + "\n"
    verdict = score_report(
        _report([SpeakerTactics(speaker="A", manipulation=["m"])]), transcript=transcript
    )
    d = _discipline(_row(verdict, "A"), "manipulation")
    assert d.rate_per_1000 == 11.43
    assert d.score == round(100.0 - d.rate_per_1000, 2) == 88.57

    report = _report(["A"])
    report.question_audit = [_q(1, QuestionOutcome.DODGED), _q(2, QuestionOutcome.ANSWERED)]
    verdict = score_report(report, transcript="A [00:01]: " + "slovo " * 600 + "\n")
    r = _discipline(_row(verdict, "A"), "responsiveness")
    assert r.rate == 0.325
    assert r.score == round(100.0 * (1.0 - r.rate), 2) == 67.5


def test_word_floor_applies_below_500_words_only() -> None:
    speakers = [SpeakerTactics(speaker="A", manipulation=["m"]), "B"]
    transcript = "A [00:01]: " + "slovo " * 100 + "\nB [00:05]: " + "slovo " * 600 + "\n"
    verdict = score_report(_report(speakers), transcript=transcript)
    row = _row(verdict, "A")
    assert row.words == 100
    assert _discipline(row, "manipulation").normalization_words == 500
    assert any("Word floor 500" in n for n in verdict.method_notes)

    transcript = "A [00:01]: " + "slovo " * 501 + "\nB [00:05]: " + "slovo " * 600 + "\n"
    verdict = score_report(_report(speakers), transcript=transcript)
    assert _discipline(_row(verdict, "A"), "manipulation").normalization_words == 501
    assert not any("Word floor" in n for n in verdict.method_notes)


def test_empty_scoreboard_has_no_winner() -> None:
    verdict = score_report(_report([]), transcript="A [00:01]: " + "slovo " * 600 + "\n")
    assert verdict.scoreboard == []
    assert verdict.winner == ""
    assert verdict.margin is None


def test_dodge_prior_mass_uses_decimal_comma() -> None:
    report = _report(["A"])
    report.question_audit = [_q(1, QuestionOutcome.DODGED), _q(2, QuestionOutcome.ANSWERED)]
    verdict = score_report(report, transcript="A [00:01]: " + "slovo " * 600 + "\n")
    detail = _discipline(_row(verdict, "A"), "responsiveness").detail
    assert "+ 0,3)" in detail and "+ 0.3)" not in detail


def test_overlap_entry_counted_and_takes_floor() -> None:
    lines = parse_lines(
        "Hosť [00:00]: Rozpočet je v poriadku a deficit klesá.\n"
        "Moderátor [00:05]: (cez seba) Ale to nie je pravda.\n"
        "Moderátor [00:07]: Pýtam sa vás na dlh.\n"
    )
    assert overlap_entries(lines) == [
        OverlapEntry(entrant="Moderátor", holder="Hosť", words=5, took_floor=True, ts="00:05")
    ]


def test_overlap_backchannel_not_counted() -> None:
    lines = parse_lines(
        "Hosť [00:00]: Rozpočet je v poriadku a deficit klesá.\n"
        "Moderátor [00:05]: (cez seba) áno.\n"
        "Hosť [00:07]: A dlh tiež klesá.\n"
    )
    assert overlap_entries(lines) == []


def test_overlap_holder_own_crosstalk_not_counted() -> None:
    lines = parse_lines(
        "Hosť [00:00]: Rozpočet je v poriadku a deficit klesá.\n"
        "Hosť [00:04]: (cez seba) a ešte k tomu dlhu poviem\n"
        "Moderátor [00:07]: Ďakujem, ďalšia otázka.\n"
    )
    assert overlap_entries(lines) == []


def test_overlap_region_at_start_skipped() -> None:
    lines = parse_lines(
        "Moderátor [00:00]: (cez seba) Dobrý večer všetkým divákom.\n"
        "Hosť [00:02]: (cez seba) Dobrý večer, ďakujem za pozvanie.\n"
        "Hosť [00:05]: Rozpočet je v poriadku.\n"
    )
    assert overlap_entries(lines) == []


def test_overlap_region_two_entrants_words_summed() -> None:
    lines = parse_lines(
        "A [00:00]: Rozpočet je v poriadku.\n"
        "B [00:02]: (cez seba) To nie je\n"
        "C [00:03]: (cez seba) Pán kolega, nechajte ho\n"
        "B [00:04]: (cez seba) pravda vôbec\n"
        "C [00:06]: Takže k veci.\n"
    )
    assert overlap_entries(lines) == [
        OverlapEntry(entrant="B", holder="A", words=5, took_floor=False, ts="00:02"),
        OverlapEntry(entrant="C", holder="A", words=4, took_floor=True, ts="00:03"),
    ]


def test_debate_lines_drop_recap() -> None:
    lines = debate_lines("A [00:10]: zostrih\nA [02:00]: jedna dva tri\n", "01:58")
    assert [ln.ts for ln in lines] == ["02:00"]


def test_overlap_mode_counts_entries_and_takeovers() -> None:
    transcript = (
        "Hosť [00:00]: Rozpočet je v poriadku a deficit klesá.\n"
        "Moderátor [00:05]: (cez seba) Ale to nie je pravda.\n"
        "Moderátor [00:07]: Pýtam sa vás na dlh.\n"
    )
    stats = transcript_speaker_stats(transcript)
    assert stats["moderátor"].interruptions_caused == 1
    assert stats["moderátor"].floor_takeovers == 1
    assert stats["hosť"].interruptions_caused == 0


def test_overlap_mode_replaces_punctuation_proxy() -> None:
    # 2 of 4 lines punctuated: the proxy would count B and A once each.
    transcript = (
        "A [00:00]: Rozpočet je v poriadku a deficit\n"
        "B [00:03]: (cez seba) áno\n"
        "A [00:05]: klesá, to je fakt.\n"
        "B [00:08]: Nie je to pravda.\n"
    )
    stats = transcript_speaker_stats(transcript)
    assert stats["a"].interruptions_caused == 0
    assert stats["b"].interruptions_caused == 0
    assert stats["b"].floor_takeovers == 0


def test_overlap_mode_ignores_regions_before_debate_start() -> None:
    transcript = (
        "Hosť [00:00]: Rozpočet je v poriadku.\n"
        "Moderátor [00:05]: (cez seba) Ale to nie je pravda.\n"
        "Hosť [02:00]: Dlh klesá.\n"
    )
    stats = transcript_speaker_stats(transcript, debate_start="01:00")
    assert "moderátor" not in stats


def test_scoreboard_copies_floor_takeovers() -> None:
    transcript = (
        "A [00:00]: " + "slovo " * 600 + "\n"
        "B [00:10]: (cez seba) To vôbec nie je pravda.\n"
        "B [00:12]: " + "slovo " * 600 + "\n"
    )
    verdict = score_report(_report(["A", "B"]), transcript=transcript)
    row = _row(verdict, "B")
    assert (row.interruptions_caused, row.floor_takeovers) == (1, 1)


_AUDIT_OVERLAP = (
    "Moderátor [00:00]: Pán Tomáš, aký je deficit?\n"
    "Erik Tomáš [00:03]: Deficit klesá a rozpočet je v poriadku.\n"
    "Moderátor [00:06]: (cez seba) Ale to predsa nie je pravda.\n"
    "Moderátor [00:08]: Pán Viskupič, reagujte.\n"
    "Marián Viskupič [00:10]: Deficit rastie, to je fakt.\n"
    "Erik Tomáš [00:13]: (cez seba) To vôbec nie je pravda.\n"
    "Marián Viskupič [00:15]: Nechajte ma dohovoriť, prosím.\n"
)


def test_audit_overlap_findings() -> None:
    report = _report(["Erik Tomáš", "Marián Viskupič"])
    notes = apply_deterministic_moderator_metrics(report, _AUDIT_OVERLAP)
    findings = report.moderator_audit.findings
    assert (
        "Vstupy do cudzej reči (z prekrývajúcej sa reči, bez krátkych prikývnutí): "
        "Moderátor: 1 (prevzal slovo 1), Erik Tomáš: 1 (prevzal slovo 0)"
    ) in findings
    assert "Moderátor vstúpil do reči hostí: Erik Tomáš: 1" in findings
    assert not any(f.startswith("Prerušenia") for f in findings)
    assert notes[-1].startswith("Interruptions (overlap mode)")


def test_audit_moderator_sentence_needs_moderator_entries() -> None:
    transcript = (
        "Marián Viskupič [00:10]: Deficit rastie, to je fakt.\n"
        "Erik Tomáš [00:13]: (cez seba) To vôbec nie je pravda.\n"
        "Marián Viskupič [00:15]: Nechajte ma dohovoriť, prosím.\n"
    )
    report = _report(["Erik Tomáš", "Marián Viskupič"])
    apply_deterministic_moderator_metrics(report, transcript)
    findings = report.moderator_audit.findings
    assert any(f.startswith("Vstupy do cudzej reči") for f in findings)
    assert not any(f.startswith("Moderátor vstúpil") for f in findings)


def test_audit_moderator_named_by_speaker_map() -> None:
    report = _report(["Juraj Blanár"])
    report.speaker_map = SpeakerMap(
        status="ok",
        source="cli",
        entries=[
            SpeakerMapEntry(label="A", name="Braňo Král", role=SpeakerRole.MODERATOR),
            SpeakerMapEntry(label="B", name="Juraj Blanár", role=SpeakerRole.GUEST),
        ],
    )
    transcript = (
        "Juraj Blanár [00:00]: Slovensko nie je izolované.\n"
        "Braňo Král [00:04]: (cez seba) Nie, máte priestor, ale\n"
        "Braňo Král [00:06]: Poďme ďalej.\n"
    )
    apply_deterministic_moderator_metrics(report, transcript)
    assert "Moderátor vstúpil do reči hostí: Juraj Blanár: 1" in report.moderator_audit.findings


def test_audit_overlap_backchannel_only_writes_nothing() -> None:
    transcript = (
        "Erik Tomáš [00:03]: Deficit klesá a rozpočet je v poriadku.\n"
        "Moderátor [00:06]: (cez seba) hm.\n"
        "Erik Tomáš [00:08]: A dlh tiež.\n"
    )
    report = _report(["Erik Tomáš"])
    apply_deterministic_moderator_metrics(report, transcript)
    findings = report.moderator_audit.findings
    assert not any(f.startswith(("Vstupy", "Moderátor vstúpil", "Prerušenia")) for f in findings)


def test_audit_punctuation_mode_unchanged() -> None:
    transcript = (
        "Moderator [00:00]: Dobrý večer, vitajte v diskusii.\n"
        "A [00:05]: Chcem povedať, že rozpočet\n"
        "B [00:08]: To nie je pravda!\n"
        "A [00:10]: Nechajte ma dohovoriť.\n"
    )
    report = _report(["A", "B"])
    notes = apply_deterministic_moderator_metrics(report, transcript)
    assert (
        "Prerušenia (deterministický proxy — vstup do reči pred dokončením vety): B: 1"
        in report.moderator_audit.findings
    )
    assert not any(f.startswith("Vstupy") for f in report.moderator_audit.findings)
    assert notes[-1].startswith("Interruptions (punctuation mode)")
