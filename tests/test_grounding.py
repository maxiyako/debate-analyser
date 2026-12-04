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
