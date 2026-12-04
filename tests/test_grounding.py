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
