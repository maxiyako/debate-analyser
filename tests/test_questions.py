"""Offline tests for the question audit (src/questions.py)."""

from __future__ import annotations

from typing import Callable

from src.questions import extract_question_candidates
from src.transcript_lines import parse_lines, ts_seconds

GUESTS = ["Erik Tomáš", "Marián Viskupič"]
LINES = parse_lines(
    "Moderátor [00:10]: Dobrý deň.\n"
    "Moderátor [00:12]: Pán Viskupič, zvýšite dane, áno alebo nie?\n"
    "Erik Tomáš [00:15]: (cez seba) To nie je pravda.\n"
    "Marián Viskupič [00:18]: "
    + "Dane nezvýšime, to vám garantujem úplne jasne a zreteľne " * 2 + "\n"
    "Moderátor [00:30]: Áno?\n"
    "Marián Viskupič [00:31]: A ešte jedna vec k tomu.\n"
    "Moderátor [00:40]: A vy, koľko to bude stáť?\n"
    "Erik Tomáš [00:45]: Uvidíme.\n"
    "Moderátor [00:50]: Ďalšia téma, prečo ste hlasovali proti?\n"
    "Marián Viskupič [00:55]: " + "slovo " * 20 + "\n"
)


def test_candidates_addressee_and_answer_span() -> None:
    items = extract_question_candidates(LINES, "Moderátor", GUESTS)
    assert [(i.id, i.timestamp, i.addressee) for i in items] == [
        (1, "00:12", "Marián Viskupič"),
        (2, "00:40", "Erik Tomáš"),
        (3, "00:50", "Marián Viskupič"),
    ]
    # The short "Áno?" does not end the answer span.
    assert items[0].answer_words == 24
    assert items[1].answer_words == 1
    assert items[0].question == "Pán Viskupič, zvýšite dane, áno alebo nie?"


def test_candidates_respect_debate_start() -> None:
    items = extract_question_candidates(LINES, "Moderátor", GUESTS, start_s=45)
    assert [i.timestamp for i in items] == ["00:50"]


def test_mixed_crosstalk_line_counts_real_speech() -> None:
    lines = parse_lines(
        "Moderátor [00:10]: Pán Viskupič, zvýšite dane, áno alebo nie?\n"
        "Marián Viskupič [00:15]: (hovorenie cez seba) Nie, nezvyšíme vôbec nič.\n"
        "Marián Viskupič [00:20]: (hovorenie cez seba)\n"
    )
    items = extract_question_candidates(lines, "Moderátor", GUESTS)
    assert [i.answer_words for i in items] == [4]


def test_fallback_addressee_stops_at_next_moderator_question() -> None:
    lines = parse_lines(
        "Moderátor [00:10]: Koľko to bude stáť podľa vás?\n"
        "Moderátor [00:12]: Pán Viskupič, zvýšite dane, áno alebo nie?\n"
        "Marián Viskupič [00:15]: Nie.\n"
    )
    # Consecutive lines merge into one turn addressed by the vocative.
    assert [(i.timestamp, i.addressee) for i in
            extract_question_candidates(lines, "Moderátor", GUESTS)] == [
        ("00:10", "Marián Viskupič")
    ]
    lines = parse_lines(
        "Moderátor [00:10]: Koľko to bude stáť podľa vás?\n"
        "Erik Tomáš [00:11]: Neviem.\n"
        "Moderátor [00:12]: Pán Viskupič, zvýšite dane, áno alebo nie?\n"
        "Marián Viskupič [00:15]: Nie.\n"
    )
    assert [(i.timestamp, i.addressee) for i in
            extract_question_candidates(lines, "Moderátor", GUESTS)] == [
        ("00:10", "Erik Tomáš"),
        ("00:12", "Marián Viskupič"),
    ]


def test_question_without_guest_before_next_question_is_skipped() -> None:
    lines = parse_lines(
        "Moderátor [00:10]: Koľko to bude stáť podľa vás?\n"
        "Moderátor [00:11]: Dobre.\n"
        "Erik Tomáš [00:20]: Neviem.\n"
    )
    # Same turn here, so the guest after the turn answers.
    assert len(extract_question_candidates(lines, "Moderátor", GUESTS)) == 1
    lines = parse_lines(
        "Moderátor [00:10]: Koľko to bude stáť podľa vás?\n"
        "Záznam [00:11]: Reklama.\n"
        "Moderátor [00:12]: Koľko to bude stáť podľa vás?\n"
        "Erik Tomáš [00:20]: Neviem.\n"
    )
    items = extract_question_candidates(lines, "Moderátor", GUESTS)
    assert [(i.timestamp, i.addressee) for i in items] == [("00:12", "Erik Tomáš")]


def test_consecutive_moderator_question_lines_form_one_candidate() -> None:
    lines = parse_lines(
        "Moderátor [00:10]: Koľko to bude stáť podľa vás?\n"
        "Moderátor [00:12]: Pán Viskupič, zvýšite dane, áno alebo nie?\n"
        "Marián Viskupič [00:15]: " + "slovo " * 20 + "\n"
    )
    items = extract_question_candidates(lines, "Moderátor", GUESTS)
    assert len(items) == 1
    assert items[0].id == 1
    assert items[0].addressee == "Marián Viskupič"
    assert items[0].answer_words == 20
    assert items[0].question == "Pán Viskupič, zvýšite dane, áno alebo nie?"


def test_turn_without_question_mark_yields_no_candidate() -> None:
    lines = parse_lines(
        "Moderátor [00:10]: Povedzte nám, ako zvýšite dane.\n"
        "Erik Tomáš [00:15]: Neviem.\n"
    )
    assert extract_question_candidates(lines, "Moderátor", GUESTS) == []


def test_question_under_four_words_yields_no_candidate() -> None:
    lines = parse_lines(
        "Moderátor [00:10]: Dane áno alebo?\n"
        "Erik Tomáš [00:15]: Neviem.\n"
    )
    assert extract_question_candidates(lines, "Moderátor", GUESTS) == []


from src.questions import (  # noqa: E402
    ClassifiedQuestion,
    QuestionClassification,
    classify_questions,
    question_balance_finding,
    question_counts,
    render_dodges,
    run_question_audit,
)
from src.report_models import (  # noqa: E402
    QuestionItem,
    QuestionKind,
    QuestionOutcome,
    SpeakerMap,
    SpeakerMapEntry,
    SpeakerRole,
)

CH, OPEN = QuestionKind.CHALLENGING, QuestionKind.OPEN
DODGED, ANSWERED, INTERRUPTED = (
    QuestionOutcome.DODGED,
    QuestionOutcome.ANSWERED,
    QuestionOutcome.INTERRUPTED,
)


def _all_dodged(prompt: str) -> QuestionClassification:
    return QuestionClassification(items=[
        ClassifiedQuestion(id=1, kind=CH, outcome=DODGED, reason="odbočil",
                           evidence=["[00:18] Dane nezvýšime, to vám garantujem"]),
        ClassifiedQuestion(id=2, kind=CH, outcome=DODGED, evidence=["Uvidíme"]),
        ClassifiedQuestion(id=3, kind=CH, outcome=DODGED,
                           evidence=["Toto sa v odpovedi nikde nenachádza vôbec"]),
    ])


def test_classification_is_validated_against_the_answer() -> None:
    items = extract_question_candidates(LINES, "Moderátor", GUESTS)
    notes = classify_questions(items, llm=_all_dodged)
    # The 1-word "Uvidíme." is a short evasion, quoted whole: a dodge, not a cut-off.
    assert [i.outcome for i in items] == [DODGED, DODGED, ANSWERED]
    assert items[0].evidence[0].startswith("[00:12] otázka:")
    assert "garantujem" in items[0].evidence[1]
    assert len(notes) == 1 and "#3" in notes[0]
    assert question_counts(items) == {
        "received": 3, "challenging": 3, "interrupted": 0, "dodged": 2, "partial": 0,
    }
    assert render_dodges(items) == [
        "[00:12] Pán Viskupič, zvýšite dane, áno alebo nie? → dodged: odbočil",
        "[00:40] A vy, koľko to bude stáť? → dodged: ",
    ]


def test_non_challenging_and_unclassified_are_not_counted() -> None:
    items = extract_question_candidates(LINES, "Moderátor", GUESTS)

    def fake(prompt: str) -> QuestionClassification:
        return QuestionClassification(items=[
            ClassifiedQuestion(id=1, kind=OPEN, outcome=DODGED, evidence=["x"]),
        ])

    notes = classify_questions(items, llm=fake)
    assert items[0].kind == OPEN and items[0].outcome is None
    assert items[1].kind == OPEN and items[2].kind == OPEN
    assert len(notes) == 2
    assert question_counts(items)["challenging"] == 0


def test_question_balance_finding() -> None:
    items = [
        QuestionItem(id=i, timestamp="00:00", addressee="A" if i < 6 else "B", question="q", kind=CH)
        for i in range(7)
    ]
    finding = question_balance_finding(items, ["A", "B"])
    assert finding is not None and "A: 6" in finding and "B: 1" in finding
    assert question_balance_finding(items[:2] + items[6:], ["A", "B"]) is None


def _smap() -> SpeakerMap:
    return SpeakerMap(status="ok", entries=[
        SpeakerMapEntry(label="a", name="Moderátor", role=SpeakerRole.MODERATOR),
        SpeakerMapEntry(label="b", name="Erik Tomáš", role=SpeakerRole.GUEST),
        SpeakerMapEntry(label="c", name="Marián Viskupič", role=SpeakerRole.GUEST),
    ])


def test_run_question_audit_and_failure() -> None:
    items, notes = run_question_audit(LINES, _smap(), llm=_all_dodged)
    assert len(items) == 3 and len(notes) == 1

    def boom(prompt: str) -> QuestionClassification:
        raise RuntimeError("vertex down")

    items, notes = run_question_audit(LINES, _smap(), llm=boom)
    assert items == [] and "failed" in notes[0]


def test_duplicate_classification_ids_are_ignored() -> None:
    items = extract_question_candidates(LINES, "Moderátor", GUESTS)

    def dup(prompt: str) -> QuestionClassification:
        return QuestionClassification(items=[
            ClassifiedQuestion(id=1, kind=CH, outcome=ANSWERED),
            ClassifiedQuestion(id=1, kind=CH, outcome=DODGED, reason="odbočil",
                               evidence=["Dane nezvýšime, to vám garantujem"]),
            ClassifiedQuestion(id=2, kind=CH, outcome=ANSWERED),
            ClassifiedQuestion(id=3, kind=CH, outcome=ANSWERED),
        ])

    notes = classify_questions(items, llm=dup)
    assert question_counts(items)["dodged"] == 0
    assert items[0].kind == OPEN and items[0].outcome is None
    assert "Question audit: duplicate classification for question 1 ignored" in notes
    assert items[2].outcome == ANSWERED


def test_invalid_enum_value_voids_only_its_own_item() -> None:
    # One bad string used to void the whole batch: no audit, responsiveness
    # silently None for everyone.
    items = extract_question_candidates(LINES, "Moderátor", GUESTS)

    def fake(prompt: str) -> QuestionClassification:
        return QuestionClassification(items=[
            ClassifiedQuestion(id=1, kind="challenging", outcome="maybe"),
            ClassifiedQuestion(id=2, kind="challenging", outcome="dodged"),
            ClassifiedQuestion(id=3, kind="nonsense", outcome="answered"),
        ])

    notes = classify_questions(items, llm=fake)
    assert items[0].kind == OPEN and items[0].outcome is None
    assert items[1].outcome == ANSWERED  # dodge without a quote; counted as challenging
    assert items[2].kind == OPEN and items[2].outcome is None
    assert question_counts(items)["challenging"] == 1
    assert [n for n in notes if "#1" in n] and [n for n in notes if "#3" in n]


def test_grounded_partial_is_counted_and_rendered() -> None:
    items = extract_question_candidates(LINES, "Moderátor", GUESTS)

    def partial(prompt: str) -> QuestionClassification:
        return QuestionClassification(items=[
            ClassifiedQuestion(id=1, kind=CH, outcome=QuestionOutcome.PARTIAL, reason="čiastočne",
                               evidence=["Dane nezvýšime, to vám garantujem"]),
        ])

    classify_questions(items, llm=partial)
    assert items[0].outcome == QuestionOutcome.PARTIAL
    assert question_counts(items)["partial"] == 1
    assert render_dodges(items) == [
        "[00:12] Pán Viskupič, zvýšite dane, áno alebo nie? → partial: čiastočne"
    ]


def test_legacy_candidates_carry_source_end_and_cut_evidence() -> None:
    items = extract_question_candidates(LINES, "Moderátor", GUESTS)
    assert {i.source for i in items} == {"legacy"}
    assert items[0].ended_by == "Moderátor [00:40]: A vy, koľko to bude stáť?"
    assert items[2].ended_by == ""
    assert [i.cut_evidence for i in items] == [False, False, False]


def test_legacy_short_answer_is_not_forced_to_interrupted() -> None:
    items = extract_question_candidates(LINES, "Moderátor", GUESTS)

    def fake(prompt: str) -> QuestionClassification:
        return QuestionClassification(items=[
            ClassifiedQuestion(id=1, kind=CH, outcome=ANSWERED),
            ClassifiedQuestion(id=2, kind=CH, outcome=INTERRUPTED),
            ClassifiedQuestion(id=3, kind=CH, outcome=ANSWERED),
        ])

    notes = classify_questions(items, llm=fake)
    assert items[1].answer_words == 1 and items[1].outcome == ANSWERED
    assert notes == ["Question audit: #2 [00:40] interrupted without cut evidence -> answered"]


def test_legacy_prompt_keeps_kind_and_gains_short_answer_rule() -> None:
    from src.questions import build_question_prompt

    prompt = build_question_prompt(extract_question_candidates(LINES, "Moderátor", GUESTS))
    assert "- challenging:" in prompt
    assert "Length is not evidence of evasion" in prompt


# --- Question audit: extraction (findings 1 and 8) ---------------------------

from src.questions import (  # noqa: E402
    AskBatch,
    ExtractedAsk,
    Turn,
    build_outcome_prompt,
    classify_outcomes,
    extract_items,
    moderator_turns,
)

KRAL, SIM, BLA = "Braňo Král", "Michal Šimečka", "Juraj Blanár"
D9_GUESTS = [SIM, BLA]
PARTIAL = QuestionOutcome.PARTIAL


def _asks(*asks: ExtractedAsk):
    return lambda prompt: AskBatch(asks=list(asks))


# d9OlQlzRbf4 27:30-27:42: Blanár's cross-talk sits inside Král's question.
CROSSTALK = parse_lines(
    "Juraj Blanár [27:30]: Slovensko je krajina, ktorá podpisuje všetky dohody.\n"
    "Juraj Blanár [27:35]: (cez seba) krajina, ktorá podpisuje a mohla povedať\n"
    "Braňo Král [27:35]: (cez seba) Pán Blanár, prečo sme potom iba na\n"
    "Braňo Král [27:37]: oni napríklad pozorovatelia\n"
    "Braňo Král [27:39]: (cez seba) Pri koalícii ochotných, kde je takmer 40\n"
    "Juraj Blanár [27:39]: (cez seba) No na to mám veľmi jednoduchú odpoveď.\n"
    "Braňo Král [27:41]: áno\n"
    "Braňo Král [27:42]: (cez seba) krajín\n"
    "Juraj Blanár [27:42]: (cez seba) Na to mám veľmi\n"
    "Juraj Blanár [27:42]: jednoducho od začiatku, pán redaktor, táto koalícia ochotných nič nedosiahla.\n"
)


def test_guest_crosstalk_does_not_split_a_turn() -> None:
    assert moderator_turns(CROSSTALK, KRAL) == [
        Turn(
            id=1,
            line_nos=[2, 3, 4, 6, 7],
            ts="27:35",
            text="Pán Blanár, prečo sme potom iba na oni napríklad pozorovatelia "
            "Pri koalícii ochotných, kde je takmer 40 áno krajín",
        )
    ]


def test_guest_clean_line_ends_a_turn() -> None:
    lines = parse_lines(
        "Braňo Král [10:00]: Pán Blanár, prečo?\n"
        "Juraj Blanár [10:02]: Lebo tak.\n"
        "Braňo Král [10:05]: A kedy?\n"
    )
    assert [t.line_nos for t in moderator_turns(lines, KRAL)] == [[0], [2]]


def test_crosstalk_question_is_one_item_with_the_answer_after_the_turn() -> None:
    llm = _asks(ExtractedAsk(
        turn_id=1, span="Pán Blanár, prečo sme potom iba na oni napríklad pozorovatelia "
        "… Pri koalícii ochotných, kde je takmer 40",
        addressee=BLA, kind="challenging", demand="Prečo je Slovensko len pozorovateľom?",
    ))
    items, fallback, notes = extract_items(CROSSTALK, KRAL, D9_GUESTS, llm=llm, batch=25)
    assert fallback == set() and notes == []
    [it] = items
    assert (it.timestamp, it.addressee, it.kind, it.source) == ("27:35", BLA, CH, "extract")
    assert it.question.startswith("Pán Blanár, prečo sme potom iba na")
    # Blanár's cross-talk inside the turn is not answer; the lines after it are.
    assert it.answer_text == (
        "Na to mám veľmi jednoducho od začiatku, pán redaktor, "
        "táto koalícia ochotných nič nedosiahla."
    )


# d9OlQlzRbf4 00:07-04:57: the cold open, the live start, and the opener with no `?`.
OPENER = parse_lines(
    "Braňo Král [00:07]: Dobrý deň, v Číne sa stretli mocní muži dnešného sveta. "
    "prešlo už pár dní. kto z nich už dozrel? vitajte v politike!\n"
    "Braňo Král [03:10]: Dobrý deň, je nedeľa, 11 hodín a vítam mojich dnešných hostí, "
    "minister zahraničných vecí Juraj Blanár a Michal Šimečka, predseda Progresívneho Slovenska.\n"
    "Michal Šimečka [03:24]: Dobrý deň, tiež ďakujem za pozvanie.\n"
    "Braňo Král [03:25]: ja som takisto rád, že ste pozvanie prijali. pán Šimečka, začnem dnes "
    "netradične u vás, opozícia dala návrh na odvolanie Juraja Blanára. nech sa páči, povedzte dôvody.\n"
    "Michal Šimečka [03:41]: Ďakujem pekne. 64 poslancov Národnej rady podáva návrh na odvolanie "
    "pána ministra zahraničia. Pán minister sa spreneveril svojej funkcii.\n"
    "Juraj Blanár [04:57]: Viete, ja sa musím usmievať nad tým, pán Šimečka, lebo ste nervózny.\n"
)
OPENER_ASKS = _asks(
    ExtractedAsk(turn_id=1, span="kto z nich už dozrel?", addressee="all", kind="challenging",
                 demand="Kto dozrel?"),
    ExtractedAsk(turn_id=2, span="pán Šimečka, začnem dnes netradične u vás … nech sa páči, povedzte dôvody",
                 addressee=SIM, kind="challenging", demand="Prečo opozícia navrhuje odvolať ministra?"),
)


def test_ask_before_any_guest_is_dropped_and_opener_without_question_mark_counts() -> None:
    items, _, notes = extract_items(OPENER, KRAL, D9_GUESTS, llm=OPENER_ASKS, batch=25)
    assert [(i.timestamp, i.addressee) for i in items] == [("03:25", SIM)]
    assert items[0].answer_text.startswith("Ďakujem pekne. 64 poslancov")
    assert items[0].answer_words == 19
    assert notes == ["Question extraction: ask 1.1 [00:07] before any guest spoke; dropped"]


def test_legacy_detector_takes_the_cold_open_question() -> None:
    # The bug the extraction fixes: the monologue question gets Šimečka's reply.
    [it] = extract_question_candidates(OPENER, KRAL, D9_GUESTS, ts_seconds("00:07"))
    assert (it.timestamp, it.addressee, it.source) == ("00:07", SIM, "legacy")


def test_span_that_does_not_ground_is_dropped_with_a_note() -> None:
    llm = _asks(ExtractedAsk(turn_id=2, span="Toto moderátor v tejto relácii nikdy nepovedal",
                             addressee=SIM, kind="challenging"))
    items, _, notes = extract_items(OPENER, KRAL, D9_GUESTS, llm=llm, batch=25)
    assert items == []
    assert notes[0].startswith("Question extraction: ask 2.1 [03:25] span not found in the turn")


def test_addressee_falls_back_to_vocative_then_next_guest() -> None:
    llm = _asks(ExtractedAsk(turn_id=2, span="nech sa páči, povedzte dôvody", addressee="all",
                             kind="challenging"))
    [it] = extract_items(OPENER, KRAL, D9_GUESTS, llm=llm, batch=25)[0]
    assert it.addressee == SIM  # "pán Šimečka" in the turn
    lines = parse_lines(
        "Juraj Blanár [10:00]: Dobrý deň.\n"
        "Braňo Král [10:05]: Koľko to bude stáť a kto to zaplatí?\n"
        "Michal Šimečka [10:08]: (cez seba) No\n"
        "Juraj Blanár [10:09]: Zaplatí to štát.\n"
    )
    llm = _asks(ExtractedAsk(turn_id=1, span="Koľko to bude stáť a kto to zaplatí?",
                             addressee="none", kind="challenging"))
    [it] = extract_items(lines, KRAL, D9_GUESTS, llm=llm, batch=25)[0]
    assert it.addressee == BLA  # the next guest with a clean line


# d9OlQlzRbf4 01:07:07-01:07:21: the moderator presses the same demand twice.
PRESS = parse_lines(
    "Michal Šimečka [01:07:07]: budeme spoločne prispievať na našu predvolebnú kampaň. "
    "Aj tam je to rozdelenie férové.\n"
    "Michal Šimečka [01:07:14]: (cez seba) rovnako ako\n"
    "Braňo Král [01:07:14]: (cez seba) Majú peniaze na to?\n"
    "Michal Šimečka [01:07:15]: áno\n"
    "Braňo Král [01:07:15]: majú.\n"
    "Braňo Král [01:07:16]: (cez seba) Aj ste sa pýtali, že z akých zdrojov?\n"
    "Michal Šimečka [01:07:16]: (cez seba) alebo si požičajú, alebo\n"
    "Michal Šimečka [01:07:17]: Áno, alebo si požičajú.\n"
    "Braňo Král [01:07:19]: Že či im niekto, ak majú na\n"
    "Braňo Král [01:07:20]: (cez seba) týka takéto\n"
    "Michal Šimečka [01:07:20]: (cez seba) to je, to je\n"
    "Braňo Král [01:07:21]: Môžte povedať ešte nejaké výsledky?\n"
    "Michal Šimečka [01:07:21]: to je ich vec. My máme peniaze od štátu za mandáty, "
    "alebo si tiež budeme musieť požičať.\n"
)


def _press_asks(repeat_to: str) -> Callable:
    return _asks(
        ExtractedAsk(turn_id=1, span="Majú peniaze na to?", addressee=SIM, kind="challenging",
                     demand="Majú Demokrati peniaze na kampaň?"),
        ExtractedAsk(turn_id=2, span="Aj ste sa pýtali, že z akých zdrojov?", addressee=repeat_to,
                     kind="challenging", demand="Z akých zdrojov?", repeat_of="1.1"),
        ExtractedAsk(turn_id=3, span="Môžte povedať ešte nejaké výsledky?", addressee=SIM, kind="open"),
    )


def test_repeat_merges_and_extends_the_answer_window() -> None:
    items, _, notes = extract_items(PRESS, KRAL, D9_GUESTS, llm=_press_asks(SIM), batch=25)
    assert notes == []
    assert [(i.timestamp, i.kind) for i in items] == [("01:07:14", CH), ("01:07:21", OPEN)]
    first = items[0]
    assert first.repeats == ["[01:07:16] Aj ste sa pýtali, že z akých zdrojov"]
    assert first.answer_text == "áno alebo si požičajú, alebo Áno, alebo si požičajú."
    assert first.cut_evidence is False
    assert first.ended_by == "Braňo Král [01:07:19]: Že či im niekto, ak majú na"
    # Šimečka's cross-talk inside the 01:07:19 turn is not part of the next answer.
    assert items[1].answer_text.startswith("to je ich vec.")


def test_repeat_to_another_guest_is_a_new_item() -> None:
    items, _, notes = extract_items(PRESS, KRAL, D9_GUESTS, llm=_press_asks(BLA), batch=25)
    assert [(i.timestamp, i.addressee) for i in items] == [
        ("01:07:14", SIM), ("01:07:16", BLA), ("01:07:21", SIM),
    ]
    assert items[0].answer_text == "áno"  # the new ask at 01:07:15 ends the window
    assert items[1].answer_words == 0
    assert notes == ["Question extraction: ask 2.1 [01:07:16] repeat_of 1.1 rejected; counted as new"]


def test_repeat_of_with_turn_prefix_still_merges() -> None:
    # Live model sometimes writes "TURN 1.1" instead of "1.1".
    llm = _asks(
        ExtractedAsk(turn_id=1, span="Majú peniaze na to?", addressee=SIM, kind="challenging",
                     demand="Majú Demokrati peniaze na kampaň?"),
        ExtractedAsk(turn_id=2, span="Aj ste sa pýtali, že z akých zdrojov?", addressee=SIM,
                     kind="challenging", demand="Z akých zdrojov?", repeat_of="TURN 1.1"),
        ExtractedAsk(turn_id=3, span="Môžte povedať ešte nejaké výsledky?", addressee=SIM, kind="open"),
    )
    items, _, notes = extract_items(PRESS, KRAL, D9_GUESTS, llm=llm, batch=25)
    assert notes == []
    assert [(i.timestamp, i.kind) for i in items] == [("01:07:14", CH), ("01:07:21", OPEN)]
    assert items[0].repeats == ["[01:07:16] Aj ste sa pýtali, že z akých zdrojov"]


def test_cut_evidence_from_crosstalk_after_the_last_answer_line() -> None:
    lines = parse_lines(
        "Juraj Blanár [20:00]: Dobrý deň.\n"
        "Braňo Král [20:01]: Pán Blanár, podpíšete to, áno alebo nie?\n"
        "Juraj Blanár [20:04]: Ja vám poviem, že tá zmluva je\n"
        "Michal Šimečka [20:06]: (cez seba) To je klamstvo!\n"
        "Michal Šimečka [20:07]: Celé je to klamstvo od začiatku do konca.\n"
    )
    llm = _asks(ExtractedAsk(turn_id=1, span="Pán Blanár, podpíšete to, áno alebo nie?",
                             addressee=BLA, kind="challenging"))
    [it] = extract_items(lines, KRAL, D9_GUESTS, llm=llm, batch=25)[0]
    assert it.cut_evidence is True


def test_cut_evidence_without_markers_reads_terminal_punctuation() -> None:
    lines = parse_lines(
        "Juraj Blanár [20:00]: Dobrý deň.\n"
        "Braňo Král [20:01]: Pán Blanár, podpíšete to, áno alebo nie?\n"
        "Juraj Blanár [20:04]: Ja vám poviem, že tá zmluva je\n"
        "Michal Šimečka [20:07]: Celé je to klamstvo od začiatku do konca.\n"
    )
    llm = _asks(ExtractedAsk(turn_id=1, span="Pán Blanár, podpíšete to, áno alebo nie?",
                             addressee=BLA, kind="challenging"))
    [it] = extract_items(lines, KRAL, D9_GUESTS, llm=llm, batch=25)[0]
    assert it.cut_evidence is True
    lines[2].text += "."
    [it] = extract_items(lines, KRAL, D9_GUESTS, llm=llm, batch=25)[0]
    assert it.cut_evidence is False


def test_earlier_asks_reach_the_next_batch() -> None:
    prompts: list[str] = []

    def llm(prompt: str) -> AskBatch:
        prompts.append(prompt)
        if "TURN 1 " in prompt:
            return AskBatch(asks=[ExtractedAsk(turn_id=1, span="Majú peniaze na to?", addressee=SIM,
                                               kind="challenging", demand="Majú peniaze?")])
        return AskBatch()

    extract_items(PRESS, KRAL, D9_GUESTS, llm=llm, batch=1)
    assert "EARLIER ASKS:\n" not in prompts[0]
    assert f"  1.1 to {SIM}: Majú peniaze?" in prompts[1]


def _d9_smap() -> SpeakerMap:
    return SpeakerMap(status="ok", debate_start="00:07", entries=[
        SpeakerMapEntry(label="Speaker A", name=KRAL, role=SpeakerRole.MODERATOR),
        SpeakerMapEntry(label="Speaker B", name=SIM, role=SpeakerRole.GUEST),
        SpeakerMapEntry(label="Speaker C", name=BLA, role=SpeakerRole.GUEST),
    ])


def test_failed_batch_alone_falls_back_to_the_question_mark_detector() -> None:
    def llm(prompt: str) -> AskBatch:
        if "TURN 1 " in prompt:
            raise RuntimeError("vertex down")
        return AskBatch(asks=[
            ExtractedAsk(turn_id=3, span="A vy, koľko to bude stáť?", addressee="Erik Tomáš", kind="challenging"),
            ExtractedAsk(turn_id=4, span="Ďalšia téma, prečo ste hlasovali proti?",
                         addressee="Marián Viskupič", kind="challenging"),
        ])

    def classify(prompt: str) -> QuestionClassification:
        return QuestionClassification(items=[
            ClassifiedQuestion(id=k, kind="challenging", outcome="answered") for k in (1, 2, 3)
        ])

    items, notes = run_question_audit(LINES, _smap(), llm=classify, extract_llm=llm, extract_batch=2)
    assert [(i.id, i.timestamp, i.source) for i in items] == [
        (1, "00:12", "legacy"), (2, "00:40", "extract"), (3, "00:50", "extract"),
    ]
    assert notes[0].startswith("Question extraction: turns 1-2 failed (vertex down)")


def test_whole_extraction_failure_falls_back_to_the_detector(monkeypatch) -> None:
    import src.questions as q

    def broken(*a, **k):
        raise ValueError("bad turn")

    monkeypatch.setattr(q, "moderator_turns", broken)
    items, notes = run_question_audit(LINES, _smap(), llm=_all_dodged, extract_llm=_asks())
    assert {i.source for i in items} == {"legacy"} and len(items) == 3
    assert notes[0] == "Question extraction failed (bad turn); `?` detector used"


def _item(id: int, text: str, *, cut: bool = False) -> QuestionItem:
    return QuestionItem(id=id, timestamp="00:10", addressee="A", question="Podpíšete to?", kind=CH,
                        answer_text=text, answer_words=len(text.split()), cut_evidence=cut)


def test_short_answers_are_judged_not_forced() -> None:
    items = [
        _item(1, "áno"),
        _item(2, "jednoznačne áno, ja to hovorím stále."),
        _item(3, "Ale veď to"),
        _item(4, "Ale veď to", cut=True),
        _item(5, ""),
        _item(6, "To je technikália."),
        _item(7, "áno"),
    ]
    prompts: list[str] = []

    def llm(prompt: str) -> QuestionClassification:
        prompts.append(prompt)
        return QuestionClassification(items=[
            ClassifiedQuestion(id=1, outcome="answered"),
            ClassifiedQuestion(id=2, outcome="answered"),
            ClassifiedQuestion(id=3, outcome="interrupted"),
            ClassifiedQuestion(id=4, outcome="interrupted"),
            ClassifiedQuestion(id=6, outcome="dodged", evidence=["To je technikália."]),
            ClassifiedQuestion(id=7, outcome="dodged", evidence=["nie"]),
        ])

    notes = classify_outcomes(items, llm=llm)
    assert [i.outcome for i in items] == [
        ANSWERED, ANSWERED, ANSWERED, INTERRUPTED, INTERRUPTED, DODGED, ANSWERED,
    ]
    assert "#5" not in prompts[0]  # no words: interrupted without asking
    assert notes == [
        "Question audit: #3 [00:10] interrupted without cut evidence -> answered",
        "Question audit: #7 [00:10] dodged without a grounded answer quote -> answered",
    ]
    assert items[5].evidence == ["[00:10] otázka: Podpíšete to?", "odpoveď: To je technikália."]


def test_whole_short_evasion_is_its_own_evidence() -> None:
    it = _item(1, "nie")

    def llm(prompt: str) -> QuestionClassification:
        return QuestionClassification(items=[ClassifiedQuestion(id=1, outcome="partial", evidence=["nie"])])

    classify_outcomes([it], llm=llm)
    assert it.outcome == PARTIAL


def test_outcome_prompt_has_no_kind_taxonomy() -> None:
    it = _item(1, "áno")
    it.demand, it.repeats, it.ended_by = "Podpíšete?", ["[00:20] Tak podpíšete?"], "Braňo Král [00:30]: Ďalej."
    prompt = build_outcome_prompt([it])
    for word in ("kind", "challenging", "procedural", "rhetorical", "open invitation"):
        assert word not in prompt
    assert "Length is not evidence of evasion" in prompt
    assert "DEMAND: Podpíšete?" in prompt
    assert "  repeated: [00:20] Tak podpíšete?" in prompt
    assert "ENDED BY: Braňo Král [00:30]: Ďalej." in prompt


def test_non_challenging_extracted_items_are_not_judged() -> None:
    it = _item(1, "áno")
    it.kind = OPEN

    def llm(prompt: str) -> QuestionClassification:
        raise AssertionError("no call expected")

    assert classify_outcomes([it], llm=llm) == []
    assert it.outcome is None


def test_run_question_audit_with_extraction() -> None:
    def classify(prompt: str) -> QuestionClassification:
        return QuestionClassification(items=[ClassifiedQuestion(id=1, outcome="interrupted")])

    items, notes = run_question_audit(PRESS, _d9_smap(), llm=classify, extract_llm=_press_asks(SIM))
    assert [(i.id, i.kind, i.outcome) for i in items] == [(1, CH, ANSWERED), (2, OPEN, None)]
    assert notes == ["Question audit: #1 [01:07:14] interrupted without cut evidence -> answered"]
