"""Workaround: one packed "citation | citation" string becomes one item per citation.

Scoring counts list items. A producer that joins several transcript citations
with " | " therefore under-counts incivility, fallacies, and manipulation.
"""

from src.agents import (
    AnalysisReport,
    BehavioralAnalysis,
    Civility,
    SpeakerTactics,
    Verdict,
    VerifiedFact,
)
from src.packed_quotes import split_packed_item, split_packed_quotes

_LABELED = (
    "Slamený panák (Strawman) – skratka: "
    "Matúš Šutaj Eštok [01:08:11]: Teraz ste to počuli. "
    "| Matúš Šutaj Eštok [01:10:09]: do kamery a im povedzte"
)


def test_labeled_finding_splits_and_keeps_the_label_on_every_piece():
    assert split_packed_item(_LABELED) == [
        "Slamený panák (Strawman) – skratka: "
        "Matúš Šutaj Eštok [01:08:11]: Teraz ste to počuli.",
        "Slamený panák (Strawman) – skratka: "
        "Matúš Šutaj Eštok [01:10:09]: do kamery a im povedzte",
    ]


def test_incivility_without_a_label_splits_into_the_citations():
    packed = (
        "Matúš Šutaj Eštok [19:56]: pán Šimečka, neviete. "
        "| Matúš Šutaj Eštok [53:49]: Skúste byť kľudný. "
        "| Matúš Šutaj Eštok [01:14:39]: si sedíte na ušiach."
    )
    assert split_packed_item(packed) == [
        "Matúš Šutaj Eštok [19:56]: pán Šimečka, neviete.",
        "Matúš Šutaj Eštok [53:49]: Skúste byť kľudný.",
        "Matúš Šutaj Eštok [01:14:39]: si sedíte na ušiach.",
    ]


def test_a_single_citation_stays_one_item():
    text = "Michal Šimečka [01:15:16]: Neskáčte mi do reči, ste drzý jak opica."
    assert split_packed_item(text) == [text]


def test_a_pipe_inside_one_citation_is_not_a_separator():
    text = "Matúš Šutaj Eštok [01:12:55]: už by stačilo tie stámiliardy | nedávame ich na zbrane."
    assert split_packed_item(text) == [text]


def test_a_subfact_pipe_is_not_a_separator():
    text = "Sub-facts: dlh je 100 miliárd: refuted (https://example.test) | deficit klesol: confirmed (https://example.test/b)"
    assert split_packed_item(text) == [text]


def test_run_analysis_splits_packed_quotes_before_validation():
    import inspect

    from src import agents

    source = inspect.getsource(agents.run_analysis)
    assert source.index("split_packed_quotes(report)") < source.index("report = validate_report(")


def test_split_packed_quotes_touches_evidence_lists_only():
    rationale = "Grounded: áno | SK: nie"
    dodge = "[02:14] Koľko? → dodged: neodpovedal | a hotovo"
    report = AnalysisReport(
        summary="zhrnutie | nie citát",
        facts=[
            VerifiedFact(
                claim="dlh",
                speaker="Matúš Šutaj Eštok",
                verdict=Verdict.MISLEADING,
                rationale=rationale,
            )
        ],
        behavioral_analysis=BehavioralAnalysis(
            speakers=[
                SpeakerTactics(
                    speaker="Matúš Šutaj Eštok",
                    speech_tactics=[_LABELED],
                    manipulation=["Matúš Šutaj Eštok [00:10]: jeden | Matúš Šutaj Eštok [00:20]: druhý"],
                    logical_fallacies=["iba jeden Matúš Šutaj Eštok [00:30]: faul"],
                    question_dodging=[dodge],
                    civility=Civility(
                        incivility=[
                            "Matúš Šutaj Eštok [19:56]: urážka | Matúš Šutaj Eštok [53:49]: druhá"
                        ],
                        fair_conduct=["Matúš Šutaj Eštok [03:48]: pochvala"],
                    ),
                    notes="poznámka | bez času",
                )
            ]
        ),
        critic_notes=["note | stays"],
    )
    assert split_packed_quotes(report) == 3
    speaker = report.behavioral_analysis.speakers[0]
    assert len(speaker.speech_tactics) == 2
    assert speaker.speech_tactics[1].startswith("Slamený panák (Strawman) – skratka:")
    assert speaker.manipulation == [
        "Matúš Šutaj Eštok [00:10]: jeden",
        "Matúš Šutaj Eštok [00:20]: druhý",
    ]
    assert speaker.logical_fallacies == ["iba jeden Matúš Šutaj Eštok [00:30]: faul"]
    assert speaker.civility.incivility == [
        "Matúš Šutaj Eštok [19:56]: urážka",
        "Matúš Šutaj Eštok [53:49]: druhá",
    ]
    assert speaker.civility.fair_conduct == ["Matúš Šutaj Eštok [03:48]: pochvala"]
    assert speaker.question_dodging == [dodge]
    assert speaker.notes == "poznámka | bez času"
    assert report.facts[0].rationale == rationale
    assert report.summary == "zhrnutie | nie citát"
    assert report.critic_notes == ["note | stays"]
