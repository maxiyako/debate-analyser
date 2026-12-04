"""Offline tests: no verdict rests on a corrected, cross-talk-only or misattributed quote."""

from __future__ import annotations

from src.agents import Severity, Verdict, VerifiedFact
from src.correction import apply_corrections
from src.report_models import EditType, TranscriptEdit
from src.transcript_lines import parse_lines
from src.validation import enforce_attribution

RAW = parse_lines(
    "Moderátor [00:10]: Podporili ste to?\n"
    "Erik Tomáš [00:12]: Strana HLas presadila zvýšenie výživného zo 40 na 135 eur pre ľudi.\n"
    "Marián Viskupič [00:20]: (cez seba) Opozícia nepodporila zvýšenie príspevku pri narodení.\n"
    "Marián Viskupič [00:25]: Vláda zobrala každej rodine 858 eur cez konsolidáciu.\n"
)
CORRECTED, LOG = apply_corrections(
    RAW,
    [
        TranscriptEdit(line_no=1, type=EditType.PROPER_NOUN, before="HLas", after="HLAS"),
        TranscriptEdit(line_no=1, type=EditType.SPELLING, before="ľudi", after="ľudí"),
    ],
    {"HLAS"},
    {"Moderátor", "Erik Tomáš", "Marián Viskupič"},
)


def _fact(speaker: str, quote: str, verdict: Verdict = Verdict.FALSE) -> VerifiedFact:
    return VerifiedFact(
        claim="c", speaker=speaker, quote=quote, verdict=verdict,
        severity=Severity.MATERIAL, sources=["https://nrsr.sk/x"],
    )


def _run(fact: VerifiedFact) -> list[str]:
    return enforce_attribution([fact], CORRECTED, RAW, LOG)


def test_quote_from_another_speaker_is_downgraded() -> None:
    fact = _fact("Marián Viskupič", "zvýšenie výživného zo 40 na 135 eur")
    notes = _run(fact)
    assert fact.verdict == Verdict.UNVERIFIED and fact.severity is None
    assert "priradenie" in notes[0]


def test_crosstalk_line_inside_the_speakers_floor_keeps_the_verdict() -> None:
    # Viskupič's cross-talk line at 00:20 runs straight into his clean line at
    # 00:25: he holds the floor, so the overlap marker does not void the quote.
    fact = _fact("Marián Viskupič", "Opozícia nepodporila zvýšenie príspevku pri narodení")
    assert _run(fact) == []
    assert fact.verdict == Verdict.FALSE


def test_case_only_name_fix_inside_the_quote_keeps_the_verdict() -> None:
    # HLas -> HLAS changes no word and not the first letter's case.
    fact = _fact("Erik Tomáš", "Strana HLAS presadila zvýšenie výživného")
    assert _run(fact) == []
    assert fact.verdict == Verdict.FALSE
    assert fact.transcript_edits == [0]


def test_spelling_only_quote_keeps_verdict_and_gets_raw_window() -> None:
    fact = _fact("Erik Tomáš", "zo 40 na 135 eur pre ľudí")
    notes = _run(fact)
    assert notes == []
    assert fact.verdict == Verdict.FALSE
    assert fact.quote_raw == "zo 40 na 135 eur pre ľudi."
    assert fact.timestamp == "00:12"
    assert fact.quote_lines == [1]
    # The HLAS fix sits outside the quoted words, so only the ľudí fix is listed.
    assert fact.transcript_edits == [1]


def test_loose_quote_below_raw_similarity_is_downgraded() -> None:
    fact = _fact(
        "Marián Viskupič",
        # Grounds at 0.83 (>= 0.80) but stays under the 0.85 raw-similarity bar.
        "Vláda vzala každej rodine 858 eur pre konsolidovaním",
    )
    notes = _run(fact)
    assert fact.verdict == Verdict.UNVERIFIED
    assert "nezhoduje" in notes[0]


def test_true_verdict_on_another_speakers_line_is_downgraded() -> None:
    fact = _fact("Marián Viskupič", "zvýšenie výživného zo 40 na 135 eur", Verdict.TRUE)
    notes = _run(fact)
    assert fact.verdict == Verdict.UNVERIFIED
    assert "priradenie" in notes[0]


def test_llm_invented_code_fields_are_overwritten() -> None:
    # Misattributed quote: nothing grounded, so invented values must not survive.
    fact = _fact("Marián Viskupič", "zvýšenie výživného zo 40 na 135 eur")
    fact.quote_raw, fact.timestamp, fact.transcript_edits = "invented", "99:99", [7]
    _run(fact)
    assert (fact.quote_raw, fact.timestamp, fact.transcript_edits) == ("", "", [])
    # Grounded quote: replaced with code-derived values.
    ok = _fact("Erik Tomáš", "zo 40 na 135 eur pre ľudí")
    ok.quote_raw, ok.timestamp, ok.transcript_edits = "invented", "99:99", [7]
    _run(ok)
    assert ok.quote_raw == "zo 40 na 135 eur pre ľudi."
    assert ok.timestamp == "00:12"
    assert ok.transcript_edits == [1]


# --- fix round 1 ------------------------------------------------------------

SPEAKERS = {"Moderátor", "Erik Tomáš", "Marián Viskupič"}


def _run_on(
    text: str,
    fact: VerifiedFact,
    edits: list[TranscriptEdit] | None = None,
    risky_words: set[str] | None = None,
    allowed: set[str] | None = None,
) -> list[str]:
    raw = parse_lines(text)
    corrected, log = apply_corrections(raw, edits or [], allowed or set(), SPEAKERS)
    return enforce_attribution(
        [fact], corrected, raw, log, risky_words=risky_words
    )


def test_ne_prefix_negation_added_by_quote_is_downgraded() -> None:
    text = "Erik Tomáš [00:12]: Premiér to povedal pred kamerami celému národu.\n"
    fact = _fact("Erik Tomáš", "Premiér to nepovedal pred kamerami celému národu")
    _run_on(text, fact)
    assert fact.verdict == Verdict.UNVERIFIED and fact.severity is None


def test_ne_prefix_negation_dropped_by_quote_is_downgraded() -> None:
    text = "Erik Tomáš [00:12]: Premiér to nepovedal pred kamerami celému národu.\n"
    fact = _fact("Erik Tomáš", "Premiér to povedal pred kamerami celému národu")
    _run_on(text, fact)
    assert fact.verdict == Verdict.UNVERIFIED


def test_unchanged_negation_keeps_accusation() -> None:
    text = "Erik Tomáš [00:12]: Premiér nikdy nepovedal pravdu pred kamerami celému národu.\n"
    fact = _fact("Erik Tomáš", "Premiér nikdy nepovedal pravdu pred kamerami celému národu")
    assert _run_on(text, fact) == []
    assert fact.verdict == Verdict.FALSE


def test_split_turn_dependent_quote_is_downgraded() -> None:
    text = "Moderátor [00:10]: Dobrý deň. Vláda zobrala každej rodine 858 eur cez konsolidáciu.\n"
    edits = [
        TranscriptEdit(
            line_no=0, type=EditType.SPLIT_TURN, before="Vláda", new_speaker="Marián Viskupič"
        )
    ]
    fact = _fact("Marián Viskupič", "Vláda zobrala každej rodine 858 eur cez konsolidáciu")
    notes = _run_on(text, fact, edits)
    assert fact.verdict == Verdict.UNVERIFIED
    assert "opravy prepisu" in notes[0]


def test_quote_from_the_first_half_of_a_split_line_keeps_the_verdict() -> None:
    # Refusing the split would leave these words with Erik Tomáš, the raw
    # line's speaker, so the split does not decide who said them.
    text = (
        "Erik Tomáš [00:10]: Vláda zobrala každej rodine 858 eur cez konsolidáciu. "
        "Ja s tým zásadne nesúhlasím a budem hlasovať proti.\n"
    )
    edits = [
        TranscriptEdit(
            line_no=0,
            type=EditType.SPLIT_TURN,
            before="Ja s tým",
            new_speaker="Marián Viskupič",
        )
    ]
    fact = _fact("Erik Tomáš", "Vláda zobrala každej rodine 858 eur cez konsolidáciu")
    notes = _run_on(text, fact, edits)
    assert fact.transcript_edits == [0]
    assert notes == []
    assert fact.verdict == Verdict.FALSE


def test_number_mismatch_with_raw_window_is_downgraded() -> None:
    text = "Marián Viskupič [00:25]: Vláda zobrala každej rodine cez konsolidáciu verejných financií 858 eur.\n"
    fact = _fact("Marián Viskupič", "Vláda zobrala každej rodine cez konsolidáciu verejných financií 585 eur")
    notes = _run_on(text, fact)
    assert fact.verdict == Verdict.UNVERIFIED
    assert "číslo" in notes[0]


def test_empty_quote_on_accusation_is_downgraded_without_crash() -> None:
    fact = _fact("Erik Tomáš", "")
    fact.quote_raw, fact.timestamp, fact.transcript_edits = "x", "99:99", [3]
    notes = _run(fact)
    assert fact.verdict == Verdict.UNVERIFIED and fact.severity is None
    assert len(notes) == 1
    assert (fact.quote_raw, fact.timestamp, fact.transcript_edits) == ("", "", [])


def test_short_quote_is_not_annotated_from_arbitrary_lines() -> None:
    accusation = _fact("Erik Tomáš", "eur")
    _run(accusation)
    assert accusation.verdict == Verdict.UNVERIFIED
    assert (accusation.quote_raw, accusation.timestamp, accusation.transcript_edits) == ("", "", [])
    true_fact = _fact("Erik Tomáš", "eur", Verdict.TRUE)
    notes = _run(true_fact)
    assert true_fact.verdict == Verdict.UNVERIFIED and "krátka" in notes[0]
    assert (true_fact.quote_raw, true_fact.timestamp, true_fact.transcript_edits) == ("", "", [])


def _reference_best_window(quote: str, text: str) -> tuple[float, str]:
    """Unoptimised best_window (no pre-filter): the behaviour to preserve."""
    import difflib

    from src.validation import normalize

    q = normalize(quote)
    toks = (text or "").split()
    if not q or not toks:
        return 0.0, ""
    n = len(q.split())
    norm = [normalize(t) for t in toks]
    best = (0.0, "")
    for i in range(max(1, len(toks) - n + 1)):
        cand = " ".join(w for w in norm[i : i + n] if w)
        ratio = difflib.SequenceMatcher(None, q, cand).ratio()
        if ratio > best[0]:
            best = (ratio, " ".join(toks[i : i + n]))
    return best


def test_best_window_prefilter_keeps_results_identical() -> None:
    from src.validation import best_window

    text = (
        "Strana HLas presadila zvýšenie výživného zo 40 na 135 eur pre ľudi. "
        "Vláda zobrala každej rodine 858 eur cez konsolidáciu. Opozícia nepodporila "
        "zvýšenie príspevku pri narodení a vláda to nepovedala pred kamerami."
    )
    quotes = [
        "zo 40 na 135 eur pre ľudí",
        "Vláda zobrala každej rodine 585 eur",
        "nepodporila zvýšenie príspevku",
        "úplne iná veta o niečom inom",
        "eur",
        "",
        "pri narodení a vláda to povedala pred kamerami navyše ešte viac slov než text",
    ]
    for q in quotes:
        assert best_window(q, text) == _reference_best_window(q, text)
    assert best_window("x", "") == (0.0, "")


def test_best_window_matches_reference_on_random_and_tied_inputs() -> None:
    import random

    from src.validation import best_window

    rng = random.Random(7)
    vocab = ["aa", "ab", "ba", "abc", "cab", "eur", "40", "135", "nie", "ne"]
    for _ in range(300):
        text = " ".join(rng.choice(vocab) for _ in range(rng.randint(1, 40)))
        quote = " ".join(rng.choice(vocab) for _ in range(rng.randint(1, 6)))
        assert best_window(quote, text) == _reference_best_window(quote, text)
    # Identical windows tie: the earliest one wins.
    assert best_window("aa ab", "aa ab x aa ab") == _reference_best_window("aa ab", "aa ab x aa ab")


# --- fix round 2 ------------------------------------------------------------


def test_negation_flip_ignores_identical_word_and_ne_form() -> None:
    from src.correction import negation_flip

    assert negation_flip("vie a nevie", "vie a nevie") is False
    assert negation_flip("vie", "nevie") is True
    assert negation_flip("nevie", "vie") is True
    assert negation_flip("to je pravda", "to nie je pravda") is True
    assert negation_flip("to nikdy nie je", "to nie je") is True


def test_verbatim_quotes_with_word_and_ne_form_keep_accusation() -> None:
    for quote in (
        "Rastie zamestnanosť a klesa nezamestnanosť v celej krajine",
        "Minister vie o probléme ale premiér nevie nič o ňom",
        "Mám dôkazy a nemám žiadny dôvod to skrývať pred vami",
    ):
        fact = _fact("Erik Tomáš", quote)
        notes = _run_on(f"Erik Tomáš [00:12]: {quote}.\n", fact)
        assert notes == [] and fact.verdict == Verdict.FALSE, quote


def test_number_run_must_match_in_order() -> None:
    line = "Erik Tomáš [00:12]: Dôchodky vzrástli zo 40 na 135 eur za posledné roky.\n"
    # '135 135' vs window '40 135' -> mismatch
    bad = _fact("Erik Tomáš", "Dôchodky vzrástli zo 135 na 135 eur")
    notes = _run_on(line, bad)
    assert bad.verdict == Verdict.UNVERIFIED and "číslo" in notes[0]
    # Quote covering only part of the window's numbers is a contiguous sub-run -> OK
    ok = _fact("Erik Tomáš", "na 135 eur za posledné roky")
    assert _run_on(line, ok) == []
    assert ok.verdict == Verdict.FALSE
    # Quote without numbers is OK
    none = _fact("Erik Tomáš", "Dôchodky vzrástli zo")
    assert _run_on(line, none) == []


# --- fix round 4 ------------------------------------------------------------


def test_spelling_edit_touching_a_known_name_is_risky() -> None:
    # 'hlas' is both a party and an ordinary word; an edit on it can decide
    # whether the quote accuses a party or says nothing.
    text = "Erik Tomáš [00:12]: Zaznel tu hlas o zvýšení daní pre všetkých ľudí.\n"
    edits = [TranscriptEdit(line_no=0, type=EditType.SPELLING, before="hlas", after="hlase")]
    fact = _fact("Erik Tomáš", "Zaznel tu hlase o zvýšení daní pre všetkých ľudí")
    notes = _run_on(text, fact, edits, risky_words={"hlas"})
    assert fact.verdict == Verdict.UNVERIFIED
    assert "opravy prepisu" in notes[0]


def test_spelling_edit_changing_a_capitalised_word_is_risky() -> None:
    text = "Erik Tomáš [00:12]: Premiér Fico to povedal pred kamerami celému národu.\n"
    edits = [TranscriptEdit(line_no=0, type=EditType.SPELLING, before="Fico", after="Fica")]
    fact = _fact("Erik Tomáš", "Premiér Fica to povedal pred kamerami celému národu")
    # In a real run name_words() supplies "fico" from the roster and briefing.
    notes = _run_on(text, fact, edits, risky_words={"fico"})
    assert fact.verdict == Verdict.UNVERIFIED
    assert "opravy prepisu" in notes[0]


def test_ordinary_spelling_edit_in_the_quote_keeps_the_verdict() -> None:
    text = "Erik Tomáš [00:12]: Zvýšili sme výživné pre ľudi v celej krajine.\n"
    edits = [TranscriptEdit(line_no=0, type=EditType.SPELLING, before="ľudi", after="ľudí")]
    fact = _fact("Erik Tomáš", "Zvýšili sme výživné pre ľudí v celej krajine")
    assert _run_on(text, fact, edits, risky_words={"hlas", "fico"}) == []
    assert fact.verdict == Verdict.FALSE


# --- attribution guard (findings 3 and 9) -------------------------------------

# d9OlQlzRbf4 01:00:53-01:01:11, copied from the corrected transcript.
POSTAL = (
    "Michal Šimečka [01:00:53]: (cez seba) voľný vzor do zahraničia\n"
    "Juraj Blanár [01:00:55]: Čo to kritizujete? 73 000 požiadalo, viete, koľko odovzdalo? 53 000.\n"
    "Juraj Blanár [01:01:00]: (cez seba) 48-tisíc. No tak a čo teraz mi vysvetlíte? Počkajte, počkajte.\n"
    "Michal Šimečka [01:01:00]: (cez seba) A tých ste nevážili? To vám je jedno, tých si nevážite? Vy\n"
    "Juraj Blanár [01:01:03]: Vydržte, veď vydržte. 12 000 voličov zo zahraničia sa kdesi stratilo. Viete, koľko prišlo ešte po voľbách, musím potom\n"
    "Juraj Blanár [01:01:11]: (cez seba) Počkajte, vydržte, viete, koľko\n"
)


def test_postal_vote_quote_over_in_run_crosstalk_keeps_misleading() -> None:
    fact = _fact(
        "Juraj Blanár",
        "73 000 požiadalo, viete, koľko odovzdalo? 53 000. ... 48-tisíc.",
        Verdict.MISLEADING,
    )
    assert _run_on(POSTAL, fact) == []
    assert fact.verdict == Verdict.MISLEADING
    assert fact.quote_lines == [1, 2] and fact.timestamp == "01:00:55"


def test_raw_support_accepts_a_hyphenated_raw_token_as_two_words() -> None:
    from src.validation import raw_quote_support

    raw = "Čo to kritizujete? 73 000 požiadalo, viete, koľko odovzdalo? 53 000.\n48-tisíc. No tak a čo teraz."
    similarity, window = raw_quote_support("73 000 požiadalo, viete, koľko odovzdalo? 53 000. ... 48-tisíc.", raw)
    assert similarity == 1.0
    assert window == "73 000 požiadalo, viete, koľko odovzdalo? 53 000. … 48-tisíc."


def test_quote_only_on_an_isolated_interjection_is_downgraded_for_false_and_true() -> None:
    quote = "A tých ste nevážili? To vám je jedno, tých si nevážite?"
    for verdict in (Verdict.FALSE, Verdict.TRUE):
        fact = _fact("Michal Šimečka", quote, verdict)
        notes = _run_on(POSTAL, fact)
        assert fact.verdict == Verdict.UNVERIFIED, verdict
        assert "prekrývajúcej" in notes[0]


def test_split_and_spelling_edits_outside_the_quote_keep_the_verdict() -> None:
    # 617000 at 01:02:42: the moderator's "O koľko?" was split out of the
    # minister's line and spelling fixes landed later in it; the quote is untouched.
    raw = parse_lines(
        "Matúš Šutaj Eštok [01:02:42]: Zvýšenie platov pre policajtov máme v programovom "
        "vyhlásení vlády. O koľko? Ja som tu 3 roky akceptoval všetko. Vítam, že chce "
        "zvýsť platy vyšetrívateľom. Budeme trva na tom, keby tá výsadba sa začala.\n"
    )
    edits = [
        TranscriptEdit(line_no=0, type=EditType.SPLIT_TURN, before="O koľko?", new_speaker="Marek Gudiak"),
        TranscriptEdit(
            line_no=0,
            type=EditType.SPELLING,
            before="zvýsť platy vyšetrívateľom",
            after="zvýšiť platy vyšetrovateľom",
        ),
        TranscriptEdit(line_no=0, type=EditType.SPELLING, before="trva", after="trvať"),
        TranscriptEdit(line_no=0, type=EditType.SPELLING, before="výsadba", after="výstavba"),
    ]
    corrected, log = apply_corrections(raw, edits, set(), {"Matúš Šutaj Eštok", "Marek Gudiak"})
    assert all(r.applied for r in log)
    fact = _fact(
        "Matúš Šutaj Eštok",
        "Zvýšenie platov pre policajtov máme v programovom vyhlásení vlády.",
        Verdict.MISLEADING,
    )
    assert enforce_attribution([fact], corrected, raw, log) == []
    assert fact.verdict == Verdict.MISLEADING
    assert fact.transcript_edits == [0]


def test_case_only_edits_keep_unless_a_name_changes_its_first_letter() -> None:
    kdh = "Erik Tomáš [00:12]: Za tento zákon hlasovalo aj KDh a celá opozícia v parlamente.\n"
    fact = _fact("Erik Tomáš", "Za tento zákon hlasovalo aj KDH a celá opozícia v parlamente")
    edits = [TranscriptEdit(line_no=0, type=EditType.PROPER_NOUN, before="KDh", after="KDH")]
    assert _run_on(kdh, fact, edits, risky_words={"kdh"}, allowed={"KDH"}) == []
    assert fact.verdict == Verdict.FALSE

    ft = "Erik Tomáš [00:12]: Podľa financial times chce Nemecko zrušiť právo veta v Únii.\n"
    fact = _fact("Erik Tomáš", "Podľa Financial Times chce Nemecko zrušiť právo veta v Únii")
    edits = [TranscriptEdit(line_no=0, type=EditType.SPELLING, before="financial times", after="Financial Times")]
    assert _run_on(ft, fact, edits, risky_words={"fico"}) == []
    assert fact.verdict == Verdict.FALSE

    hlas = "Erik Tomáš [00:12]: Tento hlas rozhodol o zvýšení daní pre všetkých ľudí.\n"
    fact = _fact("Erik Tomáš", "Tento Hlas rozhodol o zvýšení daní pre všetkých ľudí")
    edits = [TranscriptEdit(line_no=0, type=EditType.SPELLING, before="hlas", after="Hlas")]
    notes = _run_on(hlas, fact, edits, risky_words={"hlas"})
    assert fact.verdict == Verdict.UNVERIFIED and "opravy prepisu" in notes[0]


def test_proper_noun_edit_that_changes_the_name_is_downgraded() -> None:
    text = "Erik Tomáš [00:12]: Premiér Fiko to povedal pred kamerami celému národu.\n"
    edits = [TranscriptEdit(line_no=0, type=EditType.PROPER_NOUN, before="Fiko", after="Fico")]
    fact = _fact("Erik Tomáš", "Premiér Fico to povedal pred kamerami celému národu")
    notes = _run_on(text, fact, edits, allowed={"Fico"})
    assert fact.verdict == Verdict.UNVERIFIED and "opravy prepisu" in notes[0]


def test_risky_edit_outside_the_quoted_words_is_ignored() -> None:
    text = "Erik Tomáš [00:12]: Premiér Fico to povedal. Zvýšili sme výživné pre ľudí v celej krajine.\n"
    edits = [TranscriptEdit(line_no=0, type=EditType.SPELLING, before="Fico", after="Fica")]
    fact = _fact("Erik Tomáš", "Zvýšili sme výživné pre ľudí v celej krajine")
    assert _run_on(text, fact, edits, risky_words={"fico"}) == []
    assert fact.verdict == Verdict.FALSE and fact.transcript_edits == []


def test_unverified_and_contested_are_annotated_but_never_downgraded() -> None:
    unverified = _fact("Marián Viskupič", "zvýšenie výživného zo 40 na 135 eur", Verdict.UNVERIFIED)
    contested = _fact("Erik Tomáš", "zo 40 na 135 eur pre ľudí", Verdict.CONTESTED)
    assert enforce_attribution([unverified, contested], CORRECTED, RAW, LOG) == []
    assert unverified.verdict == Verdict.UNVERIFIED and unverified.timestamp == ""
    assert contested.verdict == Verdict.CONTESTED and contested.timestamp == "00:12"
