"""Offline tests for speaker runs and quote grounding (findings 4, 3, 9)."""

from __future__ import annotations

from src.transcript_lines import Run, parse_lines, speaker_runs

# d9OlQlzRbf4 45:12-45:18, copied from the corrected transcript, plus two
# synthetic closing lines.
GROWTH = parse_lines(
    "Michal Šimečka [45:12]: Bez reakcie.\n"
    "Michal Šimečka [45:13]: (cez seba) Pán minister, Slovensko malo v\n"
    "Juraj Blanár [45:13]: (cez seba) Im to nepasuje do tejto rétoriky.\n"
    "Michal Šimečka [45:16]: ročný rast v\n"
    "Michal Šimečka [45:17]: (cez seba) V minulom\n"
    "Juraj Blanár [45:17]: (cez seba) my máme\n"
    "Michal Šimečka [45:18]: 0,3\n"
    "Michal Šimečka [45:18]: (cez seba) Ja viem, že sa vám to nepáči, že majú 2, 3 % rast, na\n"
    "Juraj Blanár [45:18]: (cez seba) Viem, že sa vám, máte s tým veľký problém. Ale tá\n"
    "Juraj Blanár [45:25]: Hospodárstvo rastie a nezamestnanosť je najnižšia v histórii.\n"
    "Michal Šimečka [45:30]: To nie je pravda, pán minister.\n"
)
SIM, BLA = "Michal Šimečka", "Juraj Blanár"


def test_runs_span_other_speakers_crosstalk_and_end_at_their_clean_line() -> None:
    assert speaker_runs(GROWTH) == [
        Run(SIM, [0, 1, 3, 4, 6, 7], True),
        Run(BLA, [2], False),
        Run(BLA, [5], False),
        Run(BLA, [8, 9], True),
        Run(SIM, [10], True),
    ]


def test_isolated_interjection_is_its_own_unclean_run() -> None:
    lines = parse_lines(
        "Erik Tomáš [00:10]: Vláda zvýšila výživné.\n"
        "Marián Viskupič [00:12]: (cez seba) To nie je pravda.\n"
        "Erik Tomáš [00:14]: A pokračujem ďalej.\n"
    )
    assert speaker_runs(lines) == [
        Run("Erik Tomáš", [0, 2], True),
        Run("Marián Viskupič", [1], False),
    ]

from src.grounding import (  # noqa: E402
    GroundingKind,
    GroundingMiss,
    MissReason,
    explain_quote,
    ground_quote,
)

# d9OlQlzRbf4 11:40-11:52: Šimečka's 11:42 line runs on into his 11:46 cross-talk line.
ADJACENT = parse_lines(
    "Braňo Král [11:40]: (cez seba) Môžete reagovať. Nech sa páči, pán.\n"
    "Michal Šimečka [11:42]: akoby ste neboli členom a ministrom a to tak aj je, pretože od apríla ste nebol\n"
    "Michal Šimečka [11:46]: (cez seba) na zasadnutí európskych ministrov zahraničných vecí, naopak chodíte do Moskvy. vybrali ste si\n"
    "Braňo Král [11:46]: (cez seba) Pán Blanár môžete reagovať a bude ma zaujímať, že čo má byť výsledkom teda tej rusko-slovenskej komisie. Nech sa páči.\n"
    "Michal Šimečka [11:52]: vybrali ste si Moskvu proti\n"
)

TIMED = parse_lines(
    "Erik Tomáš [00:10]: Výživné sme zvýšili zo 40 na 135 eur.\n"
    "Marián Viskupič [00:20]: To nie je pravda.\n"
    "Erik Tomáš [01:30]: Rodiny s deťmi dostali viac peňazí ako kedykoľvek predtým.\n"
    "Marián Viskupič [05:00]: Konsolidácia zobrala rodinám 858 eur.\n"
    "Erik Tomáš [10:30]: Opozícia za to nikdy nehlasovala v parlamente.\n"
)
TOMAS, VISKUPIC = "Erik Tomáš", "Marián Viskupič"


def test_adjacent_lines_of_one_speaker_ground_as_joined() -> None:
    g = ground_quote(
        "od apríla ste nebol na zasadnutí európskych ministrov zahraničných vecí", ADJACENT, SIM
    )
    assert g is not None and g.kind == GroundingKind.JOINED
    assert g.line_nos == [1, 2] and g.ratio == 1.0
    assert g.text == "od apríla ste nebol na zasadnutí európskych ministrov zahraničných vecí"


def test_run_with_interleaved_crosstalk_grounds_the_growth_quote() -> None:
    g = ground_quote("Slovensko malo v ročný rast v V minulom 0,3", GROWTH, SIM)
    assert g is not None and g.kind == GroundingKind.JOINED
    assert g.line_nos == [1, 3, 4, 6]
    assert g.text == "Slovensko malo v ročný rast v V minulom 0,3"


def test_one_line_quote_records_its_character_span() -> None:
    g = ground_quote("Výživné sme zvýšili zo 40 na 135 eur", TIMED, TOMAS)
    assert g is not None and g.kind == GroundingKind.LINE and g.line_nos == [0]
    a, b = g.spans[0]
    assert TIMED[0].text[a:b] == "Výživné sme zvýšili zo 40 na 135 eur"


def test_fuzzy_quote_is_replaced_by_transcript_words() -> None:
    g = ground_quote("Výživné sme zvíšili zo 40 na 135 eur", TIMED, TOMAS)
    assert g is not None and 0.8 <= g.ratio < 1.0
    assert g.text == "Výživné sme zvýšili zo 40 na 135 eur"


def test_ellipsis_parts_within_120_s_ground_as_parts() -> None:
    g = ground_quote(
        "Výživné sme zvýšili zo 40 na 135 eur ... dostali viac peňazí ako kedykoľvek predtým",
        TIMED,
        TOMAS,
    )
    assert g is not None and g.kind == GroundingKind.PARTS and g.line_nos == [0, 2]
    assert g.text == "Výživné sme zvýšili zo 40 na 135 eur … dostali viac peňazí ako kedykoľvek predtým"


def test_ellipsis_parts_ten_minutes_apart_are_rejected_for_span() -> None:
    quote = "Výživné sme zvýšili zo 40 na 135 eur ... Opozícia za to nikdy nehlasovala v parlamente"
    assert ground_quote(quote, TIMED, TOMAS) is None
    assert explain_quote(quote, TIMED, TOMAS) == GroundingMiss(MissReason.SPAN)


def test_parts_out_of_transcript_order_do_not_ground() -> None:
    quote = "dostali viac peňazí ako kedykoľvek predtým ... Výživné sme zvýšili zo 40 na 135 eur"
    assert ground_quote(quote, TIMED, TOMAS) is None


def test_another_speakers_words_do_not_ground_and_name_the_speaker() -> None:
    quote = "Výživné sme zvýšili zo 40 na 135 eur"
    assert ground_quote(quote, TIMED, VISKUPIC) is None
    assert explain_quote(quote, TIMED, VISKUPIC) == GroundingMiss(MissReason.OTHER_SPEAKER, TOMAS)


def test_fabricated_and_short_quotes_report_their_reason() -> None:
    assert explain_quote("Premiér podpísal zmluvu s Bruselom včera večer", TIMED, TOMAS) == (
        GroundingMiss(MissReason.NOTHING)
    )
    assert explain_quote("eur", TIMED, TOMAS) == GroundingMiss(MissReason.SHORT)


def test_within_restricts_lines_and_none_speaker_searches_everyone() -> None:
    quote = "Výživné sme zvýšili zo 40 na 135 eur"
    assert ground_quote(quote, TIMED, TOMAS, within={2}) is None
    assert ground_quote(quote, TIMED, TOMAS, within={0}) is not None
    g = ground_quote("Konsolidácia zobrala rodinám 858 eur", TIMED, None)
    assert g is not None and g.line_nos == [3]

from src.agents import ExtractedClaim  # noqa: E402
from src.grounding import Requote, RequoteBatch, candidate_windows, ground_claims  # noqa: E402

GROWTH_QUOTE = "Slovensko malo v ročný rast v V minulom 0,3"


def _claim(cid: int, quote: str, speaker: str = SIM, claim: str = "Slovensko malo minulý rok rast 0,3 %.") -> ExtractedClaim:
    return ExtractedClaim(id=cid, claim=claim, speaker=speaker, quote=quote)


def _claims() -> list[ExtractedClaim]:
    return [
        _claim(1, GROWTH_QUOTE),
        _claim(2, "Ekonomika Slovenska vlani rástla iba o tri desatiny percenta"),
        _claim(3, "nezamestnanosť je najnižšia v histórii", claim="Nezamestnanosť je najnižšia v histórii."),
        _claim(4, "Premiér dnes ráno podpísal novú zmluvu s Bruselom", claim="Premiér podpísal zmluvu."),
    ]


def _fake(prompts: list[str]):
    def llm(prompt: str) -> RequoteBatch:
        prompts.append(prompt)
        return RequoteBatch(
            items=[
                Requote(claim_id=2, excerpt=GROWTH_QUOTE),
                Requote(claim_id=3, excerpt="none"),
                Requote(claim_id=4, excerpt="none"),
            ]
        )

    return llm


def test_ground_claims_joins_requotes_and_drops_before_checking() -> None:
    claims = _claims()
    prompts: list[str] = []
    kept, notes = ground_claims(claims, GROWTH, requote_llm=_fake(prompts))
    assert [c.id for c in kept] == [1, 2]
    one, two = kept
    assert (one.grounding, one.quote_lines, one.quote) == ("joined", [1, 3, 4, 6], GROWTH_QUOTE)
    assert one.quote_extracted == ""
    assert two.grounding == "requoted" and two.quote == GROWTH_QUOTE
    assert two.quote_extracted == "Ekonomika Slovenska vlani rástla iba o tri desatiny percenta"
    assert notes[0].startswith("Quote grounding: 0 line, 1 joined, 0 parts, 1 requoted, 2 removed")
    assert any(n.startswith('Requoted claim #2: "Ekonomika') for n in notes)
    assert any(
        n.startswith("Removed claim #3 before checking: quote matches only Juraj Blanár's words")
        for n in notes
    )
    assert any(
        n.startswith("Removed claim #4 before checking: quote matches nothing said by Michal Šimečka")
        for n in notes
    )
    assert len(prompts) == 1
    assert "CLAIM 2" in prompts[0] and "CLAIM 1" not in prompts[0]


def test_requote_excerpt_that_does_not_ground_is_dropped() -> None:
    claims = [_claim(2, "Ekonomika Slovenska vlani rástla iba o tri desatiny percenta")]
    kept, notes = ground_claims(
        claims,
        GROWTH,
        requote_llm=lambda p: RequoteBatch(items=[Requote(claim_id=2, excerpt="Slovensko rástlo rýchlo")]),
    )
    assert kept == []
    assert any("Removed claim #2 before checking" in n for n in notes)


def test_failed_requote_call_drops_every_ungrounded_claim() -> None:
    def boom(prompt: str) -> RequoteBatch:
        raise RuntimeError("vertex down")

    kept, notes = ground_claims(_claims(), GROWTH, requote_llm=boom)
    assert [c.id for c in kept] == [1]
    assert any(n.startswith("Requote call failed (vertex down); 3 ungrounded") for n in notes)


def test_llm_written_grounding_fields_are_reset() -> None:
    c = _claim(1, GROWTH_QUOTE)
    c.quote_lines, c.grounding, c.quote_extracted = [42], "line", "invented"
    ground_claims([c], GROWTH, requote_llm=_fake([]))
    assert (c.quote_lines, c.grounding, c.quote_extracted) == ([1, 3, 4, 6], "joined", "")


def test_candidate_windows_prefer_lines_with_the_claims_numbers() -> None:
    c = _claim(2, "Ekonomika Slovenska vlani rástla iba o tri desatiny percenta")
    windows = candidate_windows(c, GROWTH, speaker_runs(GROWTH))
    assert 1 <= len(windows) <= 3
    assert any(ln.text == "0,3" for ln in windows[0])
    assert all(ln.speaker == SIM for w in windows for ln in w)
    assert all(len(w) <= 12 for w in windows)
