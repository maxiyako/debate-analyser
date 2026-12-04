# Quote Grounding and Attribution Guard Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ground every claim's quote in its speaker's own transcript lines (across consecutive lines when needed) before selection, carry the line numbers to the facts, and replace the accusation guard with one attribution guard that treats True like False/Misleading and only counts edits that decide the quote.

**Architecture:** `src/transcript_lines.py` gains speaker runs and marker-free word tokens. A new `src/grounding.py` matches a quote against each run of the speaker as one token stream and returns the matched lines, character spans and the transcript's own words; it also hosts `ground_claims` (with one batched requote LLM call) that runs right after extraction. `apply_corrections` records segment provenance (`raw_speaker`, `span`, `edit_spans`) and stops leaking edit ids across segments. `src/validation.py` re-checks facts on their stored lines and `enforce_attribution` replaces `enforce_accusation_support`. `src/eval.py guard-replay` re-runs the guard offline on stored reports.

**Tech Stack:** Python 3.11, pydantic v2, dataclasses, difflib, click, pytest. Run tests with `.venv/bin/python -m pytest -q` (system python lacks deps).

**Spec:** `docs/superpowers/specs/2026-12-04-quote-grounding-design.md`. Line numbers quoted in the spec (56/57, 755/756/758) are 1-based; fixtures below use the transcript text itself.

## Global Constraints

- `src/transcript_lines.py` is a leaf: it must not import anything from `src`.
- `MIN_QUOTE_LEN = 8` normalized characters (single definition, moves to `src/grounding.py`; `src/validation.py` re-imports it).
- `GROUND_MIN_RATIO = 0.80` (fuzzy acceptance for grounding; the old 60% longest-block rule is not used for claims or facts).
- `MAX_PARTS_SPAN_S = 120` seconds from the first matched line to the last.
- Requote: one batched `generate_json` call, model `settings.judge_model or settings.gemini_model`, up to 3 windows of at most 12 lines per claim.
- No feature flag. Deterministic fixes replace old behavior directly.
- No change to scoring formulas or weights.
- `validate_evidence_list` (behavioral evidence) keeps `quote_grounded` on the transcript string.
- The fidelity gate (`src/fidelity.py`) stays accusation-only.
- Slovak downgrade reasons, verbatim: `citácia je príliš krátka na overenie`, `nepotvrdené priradenie rečníka`, `citácia len z prekrývajúcej sa reči`, `citácia sa nezhoduje s pôvodným prepisom`, `číslo alebo zápor v citácii chýba v pôvodnom prepise`, `verdikt závisí od opravy prepisu`.
- The note text `Removed ungrounded/hallucinated claim` stays only in `validate_facts`.
- Every new model field has a default, so stored reports load unchanged.
- Suite baseline: 485 passed. It stays green after every task.

## Deviations from the spec (decided while planning)

1. `Grounding` gets an extra `spans: dict[int, tuple[int, int]]` (matched character range per line) and `Line` gets `edit_spans: dict[int, tuple[int, int]]` (range of each non-split edit's `after` text inside the segment). Section 3.8 needs both to test "edit overlaps the quote's matched span".
2. `validate_facts` without `quote_lines` (old data, tests) grounds in **every** speaker's runs (`speaker=None`), not only `fact.speaker`. It is a hallucination net; misattribution stays a downgrade in `enforce_attribution`, not a removal.
3. `test_spelling_edit_changing_a_capitalised_word_is_risky` needs `risky_words={"fico"}`. The 3.8 rule ("symmetric difference contains a word in `risky_words`") does not fire with an empty set, and the capitalisation rule cannot stay because `Slovenku → Slovensku` must not be decisive. In a real run `name_words(_allowed_names(...))` supplies `fico`.
4. Claim speakers are canonicalized to the speaker-map roster before grounding, because grounding matches `claim.speaker` against line labels exactly.
5. `enforce_attribution` annotates `quote_raw`, `timestamp`, `transcript_edits`, `quote_lines` on every fact; only the downgrade rules skip Unverified and Contested.
6. The extraction prompt sentence "If you cannot find an exact supporting excerpt, do not include the claim" is left to the claim-recall spec (finding 6).
7. The grounding info note is one summary line per pipeline run: `Quote grounding: 30 line, 4 joined, 1 parts, 2 requoted, 3 removed before checking; joined #4 (3 lines), ...`.

## File map

| File | Change |
| --- | --- |
| `src/transcript_lines.py` | `spoken_tokens`, `Run`, `speaker_runs`; `Line.raw_speaker`, `Line.span`, `Line.edit_spans` |
| `src/grounding.py` (new) | `GroundingKind`, `Grounding`, `MissReason`, `GroundingMiss`, `explain_quote`, `ground_quote`; `Requote`, `RequoteBatch`, `candidate_windows`, `build_requote_prompt`, `ground_claims`, `default_requote_llm` |
| `src/correction.py` | `spans_overlap`; provenance and per-segment edit ids in `apply_corrections` |
| `src/agents.py` | `quote_lines`, `grounding`, `quote_extracted` on `ExtractedClaim` and `VerifiedFact`; wiring in `run_analysis` |
| `src/reconcile.py` | `_build_fact` copies the three fields |
| `src/interpretation.py` | `locate_window` anchors on `quote_lines[0]` |
| `src/validation.py` | `validate_facts(facts, lines)`, `validate_report(..., lines=)`, `edit_decides_quote`, `enforce_attribution` (replaces `enforce_accusation_support`, `_edit_is_risky`, `_capitalised`) |
| `src/eval.py` | `guard_originals`, `episode_lines`, `guard_replay`, CLI `guard-replay` |
| `tests/test_transcript_lines.py`, `tests/test_grounding.py` (new), `tests/test_correction.py`, `tests/test_claim_fields.py`, `tests/test_interpretation.py`, `tests/test_validation.py`, `tests/test_accusation_guard.py`, `tests/test_wiring_helpers.py`, `tests/test_guard_replay.py` (new) | tests |

---

### Task 1: Speaker runs and spoken tokens (`src/transcript_lines.py`)

**Files:**
- Modify: `src/transcript_lines.py`
- Test: `tests/test_transcript_lines.py`, `tests/test_grounding.py` (create)

**Interfaces:**
- Consumes: nothing new.
- Produces:
  - `spoken_tokens(text: str) -> list[tuple[str, int, int]]` — lowercased `\w+` words with `(start, end)` character offsets in `text`, words inside `(cez seba)` markers excluded.
  - `@dataclass class Run: speaker: str; line_nos: list[int]; clean: bool`
  - `speaker_runs(lines: list[Line]) -> list[Run]` — sorted by first line number. Uses `Line.no`, not list index.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_transcript_lines.py`:

```python
def test_spoken_tokens_skip_markers_and_keep_offsets() -> None:
    from src.transcript_lines import spoken_tokens

    text = "(cez seba) Slovensko malo 0,3"
    toks = spoken_tokens(text)
    assert [t for t, _, _ in toks] == ["slovensko", "malo", "0", "3"]
    assert [text[a:b] for _, a, b in toks] == ["Slovensko", "malo", "0", "3"]
```

Create `tests/test_grounding.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_transcript_lines.py tests/test_grounding.py -q`
Expected: FAIL with `ImportError: cannot import name 'spoken_tokens'` / `'Run'`.

- [ ] **Step 3: Implement**

In `src/transcript_lines.py`, add after `_MARKER_RE`:

```python
_WORD_RE = re.compile(r"\w+", re.UNICODE)
```

Add after `strip_markers`:

```python
def spoken_tokens(text: str) -> list[tuple[str, int, int]]:
    """Lowercased words with their character range in `text`; cross-talk markers excluded."""
    marks = [m.span() for m in _MARKER_RE.finditer(text or "")]
    return [
        (m.group().lower(), m.start(), m.end())
        for m in _WORD_RE.finditer(text or "")
        if not any(a <= m.start() < b for a, b in marks)
    ]
```

Add after `parse_lines`:

```python
@dataclass
class Run:
    """A stretch where one speaker holds the floor.

    It starts at a line of `speaker`, continues through that speaker's lines
    (clean or cross-talk) and other speakers' cross-talk lines, and ends at the
    first clean line of another speaker. `line_nos` lists only the speaker's own
    lines. A run with no clean line is an isolated interjection.
    """

    speaker: str
    line_nos: list[int]
    clean: bool


def speaker_runs(lines: list[Line]) -> list[Run]:
    open_runs: dict[str, Run] = {}
    done: list[Run] = []
    for ln in lines:
        if not ln.crosstalk:
            for who in [w for w in open_runs if w != ln.speaker]:
                done.append(open_runs.pop(who))
        run = open_runs.setdefault(ln.speaker, Run(ln.speaker, [], False))
        run.line_nos.append(ln.no)
        run.clean = run.clean or not ln.crosstalk
    done.extend(open_runs.values())
    return sorted(done, key=lambda r: r.line_nos[0])
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_transcript_lines.py tests/test_grounding.py -q`
Expected: PASS. Then `.venv/bin/python -m pytest -q` — 488 passed.

- [ ] **Step 5: Commit**

```bash
git add src/transcript_lines.py tests/test_transcript_lines.py tests/test_grounding.py
git commit -m "feat: speaker runs and marker-free word tokens"
```

---

### Task 2: Quote grounding core (`src/grounding.py`)

**Files:**
- Create: `src/grounding.py`
- Test: `tests/test_grounding.py`

**Interfaces:**
- Consumes: `Line`, `Run`, `speaker_runs`, `spoken_tokens`, `strip_markers` from Task 1.
- Produces:
  - `MIN_QUOTE_LEN = 8`, `GROUND_MIN_RATIO = 0.80`, `MAX_PARTS_SPAN_S = 120`, `ELLIPSIS_RE`
  - `class GroundingKind(str, Enum)`: `LINE="line"`, `JOINED="joined"`, `PARTS="parts"`, `REQUOTED="requoted"`
  - `@dataclass Grounding(kind: GroundingKind, line_nos: list[int], text: str, ratio: float, spans: dict[int, tuple[int, int]] = {})` — `spans[no]` is the matched char range inside `Line.text` of line `no`.
  - `class MissReason(str, Enum)`: `SHORT`, `NOTHING`, `OTHER_SPEAKER`, `SPAN`
  - `@dataclass GroundingMiss(reason: MissReason, other_speaker: str = "")`
  - `explain_quote(quote: str, lines: list[Line], speaker: str | None, *, within: set[int] | None = None, diagnose: bool = True) -> Grounding | GroundingMiss`
  - `ground_quote(quote: str, lines: list[Line], speaker: str | None, *, within: set[int] | None = None) -> Grounding | None`
  - `speaker=None` searches every speaker's runs; `within` restricts the searched lines.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_grounding.py`:

```python
from src.grounding import (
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_grounding.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.grounding'`.

- [ ] **Step 3: Implement**

Create `src/grounding.py`:

```python
"""Ground a quote in its speaker's own words (findings 4, 3, 9).

A quote is matched against each speaker run as one token stream, so a quote
that spans consecutive lines of one speaker's floor grounds like a one-line
quote. Labels, timestamps and other speakers' lines never sit inside the
searched text.
"""

from __future__ import annotations

import difflib
import re
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum

from src.transcript_lines import Line, Run, speaker_runs, spoken_tokens, strip_markers

MIN_QUOTE_LEN = 8
GROUND_MIN_RATIO = 0.80
# Declared ceiling: keeps a quote from being assembled out of a whole debate.
MAX_PARTS_SPAN_S = 120
ELLIPSIS_RE = re.compile(r"\s*(?:\.{2,}|…)\s*")
_WORD_RE = re.compile(r"\w+", re.UNICODE)


class GroundingKind(str, Enum):
    LINE = "line"  # one line
    JOINED = "joined"  # consecutive lines of one run
    PARTS = "parts"  # ellipsis parts, each found on its own
    REQUOTED = "requoted"  # quote replaced by transcript words


@dataclass
class Grounding:
    kind: GroundingKind
    line_nos: list[int]
    text: str
    ratio: float
    spans: dict[int, tuple[int, int]] = field(default_factory=dict)


class MissReason(str, Enum):
    SHORT = "short"
    NOTHING = "nothing"
    OTHER_SPEAKER = "other_speaker"
    SPAN = "span"


@dataclass
class GroundingMiss:
    reason: MissReason
    other_speaker: str = ""


@dataclass
class _Hit:
    start: tuple[int, int]
    end: tuple[int, int]
    spans: dict[int, tuple[int, int]]
    first_s: int
    last_s: int
    ratio: float


_Token = tuple[str, int, int, int]  # word, line no, start, end


def _quote_parts(quote: str) -> list[list[str]]:
    parts = [_WORD_RE.findall(p.lower()) for p in ELLIPSIS_RE.split(quote or "")]
    return [p for p in parts if len(" ".join(p)) >= MIN_QUOTE_LEN]


def _stream(run: Run, by_no: dict[int, Line], within: set[int] | None) -> list[_Token]:
    return [
        (word, no, a, b)
        for no in run.line_nos
        if within is None or no in within
        for word, a, b in spoken_tokens(by_no[no].text)
    ]


def _matches(q: list[str], toks: list[str]) -> list[tuple[int, int, float]]:
    """Every exact occurrence of `q`; failing that, the best window at GROUND_MIN_RATIO or above."""
    n = len(q)
    exact = [(i, i + n, 1.0) for i in range(len(toks) - n + 1) if toks[i : i + n] == q]
    if exact or not toks:
        return exact
    qs = " ".join(q)
    q_chars = Counter(qs)
    cands: list[tuple[float, int, str]] = []
    for i in range(max(1, len(toks) - n + 1)):
        cand = " ".join(toks[i : i + n])
        c_chars = Counter(cand)
        shared = sum(min(v, c_chars[c]) for c, v in q_chars.items())
        cands.append((2.0 * shared / (len(qs) + len(cand)), i, cand))
    cands.sort(key=lambda c: (-c[0], c[1]))
    best, best_i = GROUND_MIN_RATIO, -1
    for bound, i, cand in cands:
        if bound < best:
            break
        ratio = difflib.SequenceMatcher(None, qs, cand).ratio()
        if ratio > best or (ratio == best and best_i < 0):
            best, best_i = ratio, i
    if best_i < 0:
        return []
    return [(best_i, min(best_i + n, len(toks)), best)]


def _hit(chunk: list[_Token], by_no: dict[int, Line], ratio: float) -> _Hit:
    spans: dict[int, tuple[int, int]] = {}
    for _, no, a, b in chunk:
        lo, hi = spans.get(no, (a, b))
        spans[no] = (min(lo, a), max(hi, b))
    nos = list(spans)
    return _Hit(
        start=(chunk[0][1], chunk[0][2]),
        end=(chunk[-1][1], chunk[-1][3]),
        spans=spans,
        first_s=by_no[nos[0]].seconds,
        last_s=by_no[nos[-1]].seconds,
        ratio=ratio,
    )


def _chain(per_part: list[list[_Hit]]) -> list[_Hit] | None:
    """One hit per part, in transcript order, all within MAX_PARTS_SPAN_S of the first."""
    for anchor in sorted(per_part[0], key=lambda h: (-h.ratio, h.start)):
        picked = [anchor]
        for hits in per_part[1:]:
            ok = [
                h
                for h in hits
                if h.start >= picked[-1].end and h.last_s - anchor.first_s <= MAX_PARTS_SPAN_S
            ]
            if not ok:
                break
            picked.append(min(ok, key=lambda h: (-h.ratio, h.start)))
        else:
            return picked
    return None


def _build(picked: list[_Hit], by_no: dict[int, Line]) -> Grounding:
    spans: dict[int, tuple[int, int]] = {}
    for h in picked:
        for no, (a, b) in h.spans.items():
            lo, hi = spans.get(no, (a, b))
            spans[no] = (min(lo, a), max(hi, b))
    text = " … ".join(
        " ".join(strip_markers(by_no[no].text[a:b]) for no, (a, b) in h.spans.items())
        for h in picked
    )
    line_nos = sorted(spans)
    if len(picked) > 1:
        kind = GroundingKind.PARTS
    elif len(line_nos) > 1:
        kind = GroundingKind.JOINED
    else:
        kind = GroundingKind.LINE
    return Grounding(kind, line_nos, text, min(h.ratio for h in picked), spans)


def _ground(
    parts: list[list[str]], runs: list[Run], by_no: dict[int, Line], within: set[int] | None
) -> Grounding | MissReason:
    per_part: list[list[_Hit]] = []
    for q in parts:
        hits: list[_Hit] = []
        for run in runs:
            stream = _stream(run, by_no, within)
            toks = [t[0] for t in stream]
            hits.extend(_hit(stream[i:j], by_no, r) for i, j, r in _matches(q, toks))
        if not hits:
            return MissReason.NOTHING
        per_part.append(hits)
    picked = _chain(per_part)
    return _build(picked, by_no) if picked else MissReason.SPAN


def explain_quote(
    quote: str,
    lines: list[Line],
    speaker: str | None,
    *,
    within: set[int] | None = None,
    diagnose: bool = True,
) -> Grounding | GroundingMiss:
    """Ground `quote` in `speaker`'s runs (every speaker's when None); on failure say why.

    Only parts of at least MIN_QUOTE_LEN normalized characters count. Grounding
    never uses another speaker's lines; with `diagnose`, a quote found only
    under another speaker is reported as OTHER_SPEAKER.
    """
    parts = _quote_parts(quote)
    if not parts:
        return GroundingMiss(MissReason.SHORT)
    by_no = {ln.no: ln for ln in lines}
    runs = speaker_runs(lines)
    own = [r for r in runs if speaker is None or r.speaker == speaker]
    found = _ground(parts, own, by_no, within)
    if isinstance(found, Grounding):
        return found
    if diagnose and found == MissReason.NOTHING and speaker is not None:
        for other in sorted({r.speaker for r in runs} - {speaker}):
            theirs = [r for r in runs if r.speaker == other]
            if isinstance(_ground(parts, theirs, by_no, within), Grounding):
                return GroundingMiss(MissReason.OTHER_SPEAKER, other)
    return GroundingMiss(found)


def ground_quote(
    quote: str, lines: list[Line], speaker: str | None, *, within: set[int] | None = None
) -> Grounding | None:
    found = explain_quote(quote, lines, speaker, within=within, diagnose=False)
    return found if isinstance(found, Grounding) else None
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_grounding.py -q`
Expected: PASS. Then `.venv/bin/python -m pytest -q` — all green.

- [ ] **Step 5: Commit**

```bash
git add src/grounding.py tests/test_grounding.py
git commit -m "feat: ground quotes in the speaker's own runs"
```

---

### Task 3: Segment provenance in `apply_corrections` (`src/correction.py`)

**Files:**
- Modify: `src/transcript_lines.py` (`Line` fields)
- Modify: `src/correction.py:175-258` (`apply_corrections`), plus two helpers
- Test: `tests/test_correction.py`

**Interfaces:**
- Consumes: `Line`.
- Produces:
  - `Line.raw_speaker: str | None = None` (None means same as `speaker`), `Line.span: tuple[int, int] | None = None` (range in the corrected raw line), `Line.edit_spans: dict[int, tuple[int, int]]` (non-split edit id → range of its `after` text inside this line's `text`).
  - `spans_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool` in `src/correction.py` (an empty range overlaps when it lies inside or on the edge of `b`).
  - Every line returned by `apply_corrections` has `raw_speaker`, `span`, `edit_spans` set. A split segment keeps only the non-split edits that overlap it and the split ids of the cuts at its own two ends.

- [ ] **Step 1: Write the failing tests**

In `tests/test_correction.py`, extend `test_apply_records_log_and_edit_ids` with these asserts at the end:

```python
    assert out[0].raw_speaker == "Erik Tomáš"
    assert out[0].span == (0, len(out[0].text))
    assert {i: out[0].text[a:b] for i, (a, b) in out[0].edit_spans.items()} == {0: "HLAS", 2: "ľudí"}
```

In `test_split_turn_preserves_text_and_alternates_speakers`, replace the comment and assert:

```python
    # Both cuts shaped every segment, so every segment carries both edit ids.
    assert [ln.edit_ids for ln in out] == [[0, 1], [0, 1], [0, 1]]
```

with:

```python
    # A segment carries only the cuts at its own two ends.
    assert [ln.edit_ids for ln in out] == [[1], [0, 1], [0]]
    assert all(ln.raw_speaker == "Moderátor" for ln in out)
    assert [lines[0].text[a:b] for a, b in (ln.span for ln in out)] == [ln.text for ln in out]
```

Append:

```python
def test_edit_spans_follow_later_edits_that_shift_the_text() -> None:
    lines = parse_lines("Erik Tomáš [00:12]: HLas napl nela sľub pre ľudi.\n")
    edits = [
        TranscriptEdit(line_no=0, type=S, before="ľudi", after="ľudí"),
        TranscriptEdit(line_no=0, type=WB, before="napl nela", after="naplnila"),
    ]
    out, _ = apply_corrections(lines, edits, NAMES, SPEAKERS)
    assert out[0].text == "HLas naplnila sľub pre ľudí."
    assert {i: out[0].text[a:b] for i, (a, b) in out[0].edit_spans.items()} == {
        0: "ľudí",
        1: "naplnila",
    }


def test_segment_edit_ids_do_not_leak_across_segments() -> None:
    lines = parse_lines("Erik Tomáš [00:12]: Pre ľudi to robíme. Ja nesúhlasím s tým navrhom.\n")
    edits = [
        TranscriptEdit(line_no=0, type=S, before="ľudi", after="ľudí"),
        TranscriptEdit(
            line_no=0, type=EditType.SPLIT_TURN, before="Ja nesúhlasím", new_speaker="Marián Viskupič"
        ),
        TranscriptEdit(line_no=0, type=S, before="navrhom", after="návrhom"),
    ]
    out, log = apply_corrections(lines, edits, NAMES, SPEAKERS)
    assert all(r.applied for r in log)
    assert [(ln.speaker, ln.text) for ln in out] == [
        ("Erik Tomáš", "Pre ľudí to robíme."),
        ("Marián Viskupič", "Ja nesúhlasím"),
        ("Erik Tomáš", "s tým návrhom."),
    ]
    assert [ln.edit_ids for ln in out] == [[0, 1], [1], [1, 2]]
    assert all(ln.raw_speaker == "Erik Tomáš" for ln in out)
    assert out[0].edit_spans == {0: (4, 8)}
    assert {i: out[2].text[a:b] for i, (a, b) in out[2].edit_spans.items()} == {2: "návrhom"}
    corrected_raw = "Pre ľudí to robíme. Ja nesúhlasím s tým návrhom."
    assert [corrected_raw[a:b] for a, b in (ln.span for ln in out)] == [ln.text for ln in out]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_correction.py -q`
Expected: FAIL (`AttributeError: 'Line' object has no attribute 'raw_speaker'`).

- [ ] **Step 3: Implement**

In `src/transcript_lines.py`, extend `Line`:

```python
@dataclass
class Line:
    no: int
    speaker: str
    ts: str
    text: str
    raw_no: int | None = None
    edit_ids: list[int] = field(default_factory=list)
    raw_speaker: str | None = None
    span: tuple[int, int] | None = None
    edit_spans: dict[int, tuple[int, int]] = field(default_factory=dict)
```

In `src/correction.py`, add above `apply_corrections`:

```python
def spans_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    """True when character ranges share a character; an empty range counts inside or on b's edge."""
    if a[0] == a[1]:
        return b[0] <= a[0] <= b[1]
    return a[0] < b[1] and b[0] < a[1]


def _shift_spans(spans: dict[int, tuple[int, int]], pos: int, old: int, new: int) -> None:
    """Keep recorded edit ranges valid after text[pos:pos+old] became `new` characters long."""
    delta, end = new - old, pos + old
    for eid, (a, b) in spans.items():
        if a >= end:
            spans[eid] = (a + delta, b + delta)
        elif b > pos:
            spans[eid] = (min(a, pos), max(b + delta, pos + new))
```

Replace the body of `apply_corrections` (from `work = ...` to `return out, log`) with:

```python
    work = [replace(ln, edit_ids=list(ln.edit_ids)) for ln in lines]
    log: list[EditResult] = []
    splits: dict[int, list[int]] = {}
    spans: dict[int, dict[int, tuple[int, int]]] = {}
    for edit in edits:
        eid = len(log)
        if not 0 <= edit.line_no < len(work):
            log.append(EditResult(id=eid, edit=edit, applied=False, rule="line"))
            continue
        ln = work[edit.line_no]
        rule = check_edit(edit, ln.text, allowed_names, speaker_names)
        log.append(EditResult(id=eid, edit=edit, applied=not rule, rule=rule))
        if rule:
            continue
        ln.edit_ids.append(eid)
        if edit.type == EditType.SPLIT_TURN:
            splits.setdefault(edit.line_no, []).append(eid)
        else:
            pos = _find_word(ln.text, edit.before)
            ln.text = ln.text[:pos] + edit.after + ln.text[pos + len(edit.before) :]
            line_spans = spans.setdefault(edit.line_no, {})
            _shift_spans(line_spans, pos, len(edit.before), len(edit.after))
            line_spans[eid] = (pos, pos + len(edit.after))

    out: list[Line] = []
    for idx, ln in enumerate(work):
        line_spans = spans.get(idx, {})
        cuts: list[tuple[int, int]] = []
        for eid in splits.get(idx, []):
            pos = _find_word(ln.text, log[eid].edit.before)
            if pos <= 0 or any(p == pos for p, _ in cuts):
                log[eid] = log[eid].model_copy(update={"applied": False, "rule": "split"})
                ln.edit_ids.remove(eid)
            else:
                cuts.append((pos, eid))
        if not cuts:
            out.append(
                replace(
                    ln,
                    raw_speaker=ln.speaker,
                    span=(0, len(ln.text)),
                    edit_spans=dict(line_spans),
                )
            )
            continue
        # Guest line: a foreign new_speaker takes only `before`; the tail
        # reverts to the guest unless another cut already sits at that end.
        # tail_owners (default Moderátor / Záznam) keep the old takeover
        # (intro: guest gets the tail).
        owners = {
            s.casefold()
            for s in (tail_owners if tail_owners is not None else {"Moderátor", "Záznam"})
        }
        points: list[tuple[int, str, int]] = [
            (pos, log[eid].edit.new_speaker, eid) for pos, eid in cuts
        ]
        if ln.speaker.casefold() not in owners:
            occupied = {p for p, _, _ in points}
            for pos, eid in cuts:
                edit = log[eid].edit
                if edit.new_speaker == ln.speaker:
                    continue
                end = pos + len(edit.before)
                if end not in occupied:
                    points.append((end, ln.speaker, eid))
                    occupied.add(end)
        points.sort(key=lambda c: c[0])
        split_ids = {eid for _, eid in cuts}
        base_ids = [i for i in ln.edit_ids if i not in split_ids]
        bounds = [0, *(p for p, _, _ in points), len(ln.text)]
        speakers = [ln.speaker, *(who for _, who, _ in points)]
        cut_ids = [None, *(eid for _, _, eid in points), None]
        # A segment depends on the cuts at its own two ends and on the edits
        # that rewrote its own text, not on edits elsewhere in the raw line.
        for j, speaker in enumerate(speakers):
            chunk = ln.text[bounds[j] : bounds[j + 1]]
            text = chunk.strip()
            if not text:
                continue
            start = bounds[j] + len(chunk) - len(chunk.lstrip())
            end = start + len(text)
            own = {
                eid: (max(a, start) - start, min(b, end) - start)
                for eid, (a, b) in line_spans.items()
                if spans_overlap((a, b), (start, end))
            }
            ids = {i for i in base_ids if i in own}
            ids |= {i for i in (cut_ids[j], cut_ids[j + 1]) if i is not None}
            out.append(
                replace(
                    ln,
                    speaker=speaker,
                    text=text,
                    edit_ids=sorted(ids),
                    raw_speaker=ln.speaker,
                    span=(start, end),
                    edit_spans=own,
                )
            )
    for i, ln in enumerate(out):
        ln.no = i
    return out, log
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_correction.py -q`
Expected: PASS.

Run: `.venv/bin/python -m pytest -q`
Expected: all green. The old guard still reads `edit_ids` of whole hit lines, and every segment of the split test keeps split id 0, so `tests/test_accusation_guard.py` passes unchanged until Task 7 rewrites it.

- [ ] **Step 5: Commit**

```bash
git add src/transcript_lines.py src/correction.py tests/test_correction.py
git commit -m "feat: record segment provenance and stop leaking edit ids across split segments"
```

---

### Task 4: Grounding fields on claims and facts; window anchor

**Files:**
- Modify: `src/agents.py` (`VerifiedFact` after `claim_extracted`, `ExtractedClaim` after `related_claim_ids`)
- Modify: `src/reconcile.py:364-388` (`_build_fact`)
- Modify: `src/interpretation.py:82-96` (`locate_window`)
- Test: `tests/test_claim_fields.py`, `tests/test_interpretation.py`

**Interfaces:**
- Produces on both `ExtractedClaim` and `VerifiedFact`: `quote_lines: list[int] = []`, `grounding: str = ""` (a `GroundingKind` value), `quote_extracted: str = ""`. Set only by code.
- `_build_fact` copies them from claim to fact.
- `locate_window(lines, claim, size)` uses `claim.quote_lines[0]` (matched against `Line.no`) when present; otherwise the old probe search.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_claim_fields.py`:

```python
def test_grounding_fields_default_empty_and_reach_the_fact() -> None:
    c = ExtractedClaim(id=1, claim="c", speaker="X", quote="q")
    assert (c.quote_lines, c.grounding, c.quote_extracted) == ([], "", "")
    f = VerifiedFact(claim="c", speaker="X", verdict=Verdict.TRUE)
    assert (f.quote_lines, f.grounding, f.quote_extracted) == ([], "", "")
    c.quote_lines, c.grounding, c.quote_extracted = [3, 4], "requoted", "pôvodná citácia"
    facts, _ = reconcile_checks(ExtractedClaims(claims=[c]), None, None, set())
    assert (facts[0].quote_lines, facts[0].grounding, facts[0].quote_extracted) == (
        [3, 4],
        "requoted",
        "pôvodná citácia",
    )
```

Append to `tests/test_interpretation.py` (window section):

```python
def test_window_anchors_on_the_grounded_line_without_searching() -> None:
    c = claim(quote="qqq zzz xxx www vvv kkk", quote_lines=[4])
    w = locate_window(LINES, c, size=1)
    assert "Michal Šimečka [09:04]" in w and "Michal Šimečka [09:12]" in w and "[09:20]" in w
    assert "[08:58]" not in w
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_claim_fields.py tests/test_interpretation.py -q`
Expected: FAIL (`AttributeError`/pydantic `extra` error on `quote_lines`).

- [ ] **Step 3: Implement**

In `src/agents.py`, `VerifiedFact`, after the `claim_extracted` field:

```python
    quote_lines: list[int] = Field(
        default_factory=list,
        description="Transcript line numbers the quote came from (set in code).",
    )
    grounding: str = Field(
        default="",
        description="How the quote was grounded: line, joined, parts or requoted (set in code).",
    )
    quote_extracted: str = Field(
        default="",
        description="Original extracted quote when grounding replaced it (set in code).",
    )
```

In `ExtractedClaim`, after `related_claim_ids`:

```python
    quote_lines: list[int] = Field(
        default_factory=list,
        description="Set in code by quote grounding; leave empty.",
    )
    grounding: str = Field(
        default="",
        description="Set in code by quote grounding; leave empty.",
    )
    quote_extracted: str = Field(
        default="",
        description="Set in code by quote grounding; leave empty.",
    )
```

In `src/reconcile.py` `_build_fact`, add to the `VerifiedFact(...)` call after `claim_extracted=claim.claim_extracted,`:

```python
        quote_lines=list(claim.quote_lines),
        grounding=claim.grounding,
        quote_extracted=claim.quote_extracted,
```

In `src/interpretation.py`, replace `locate_window`:

```python
def locate_window(lines: list[Line], claim: ExtractedClaim, size: int) -> str:
    """Transcript lines around the line where the quote starts; empty when not found."""
    if claim.quote_lines:
        at = next((i for i, ln in enumerate(lines) if ln.no == claim.quote_lines[0]), -1)
        if at >= 0:
            return format_lines(lines[max(0, at - size) : at + size + 1])
    probe = " ".join((claim.quote or "").split()[:_PROBE_WORDS])
    if not probe:
        return ""
    own = [i for i, ln in enumerate(lines) if ln.speaker == claim.speaker]
    for pool in (own, range(len(lines))):
        best_i, best = -1, 0.0
        for i in pool:
            score, _ = best_window(probe, lines[i].text)
            if score > best:
                best, best_i = score, i
        if best_i >= 0 and best >= DEFAULT_MIN_RATIO:
            return format_lines(lines[max(0, best_i - size) : best_i + size + 1])
    return ""
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_claim_fields.py tests/test_interpretation.py -q` — PASS.
Run: `.venv/bin/python -m pytest -q` — all green.

- [ ] **Step 5: Commit**

```bash
git add src/agents.py src/reconcile.py src/interpretation.py tests/test_claim_fields.py tests/test_interpretation.py
git commit -m "feat: carry quote lines and grounding kind from claims to facts"
```

---

### Task 5: Ground claims before selection, with one requote call (`src/grounding.py`)

**Files:**
- Modify: `src/grounding.py` (append)
- Test: `tests/test_grounding.py`

**Interfaces:**
- Consumes: `explain_quote`, `ground_quote`, `Grounding`, `GroundingKind`, `GroundingMiss`, `MissReason`, `MAX_PARTS_SPAN_S` (Task 2); `speaker_runs`, `format_lines`, `strip_markers`; `number_tokens` from `src.correction`; `best_window` from `src.validation` (imported inside the function to avoid a cycle: `validation` imports `grounding`).
- Produces:
  - `class Requote(BaseModel): claim_id: int; excerpt: str`
  - `class RequoteBatch(BaseModel): items: list[Requote] = []`
  - `REQUOTE_WINDOWS = 3`, `REQUOTE_WINDOW_LINES = 12`
  - `candidate_windows(claim: ExtractedClaim, lines: list[Line], runs: list[Run]) -> list[list[Line]]`
  - `build_requote_prompt(claims: list[ExtractedClaim], windows: dict[int, list[list[Line]]]) -> str`
  - `ground_claims(claims: list[ExtractedClaim], lines: list[Line], *, requote_llm: Callable[[str], RequoteBatch]) -> tuple[list[ExtractedClaim], list[str]]` — mutates claims in place (`quote`, `quote_lines`, `grounding`, `quote_extracted`), returns the grounded ones in input order and notes (summary note first).
  - `default_requote_llm(settings: Settings) -> Callable[[str], RequoteBatch]`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_grounding.py`:

```python
import pytest

from src.agents import ExtractedClaim
from src.grounding import Requote, RequoteBatch, candidate_windows, ground_claims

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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_grounding.py -q`
Expected: FAIL with `ImportError: cannot import name 'Requote'`.

- [ ] **Step 3: Implement**

In `src/grounding.py`, extend the imports:

```python
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Callable

from pydantic import BaseModel, Field

from src.correction import number_tokens
from src.transcript_lines import Line, Run, format_lines, speaker_runs, spoken_tokens, strip_markers

if TYPE_CHECKING:
    from config import Settings
    from src.agents import ExtractedClaim
```

Append to `src/grounding.py`:

```python
REQUOTE_WINDOWS = 3
REQUOTE_WINDOW_LINES = 12


class Requote(BaseModel):
    claim_id: int
    excerpt: str = Field(description='Words copied exactly from one window, or "none".')


class RequoteBatch(BaseModel):
    items: list[Requote] = Field(default_factory=list)


def candidate_windows(claim: ExtractedClaim, lines: list[Line], runs: list[Run]) -> list[list[Line]]:
    """Slices of the speaker's own runs where the claim may have been said.

    Lines sharing the claim's number tokens rank first, then lines most similar
    to the failed quote. Each run gives at most one window.
    """
    from src.validation import best_window

    by_no = {ln.no: ln for ln in lines}
    nums = set(number_tokens(f"{claim.claim} {claim.quote}"))
    scored: list[tuple[int, float, int, int]] = []
    for r_i, run in enumerate(runs):
        if run.speaker != claim.speaker:
            continue
        for k, no in enumerate(run.line_nos):
            text = strip_markers(by_no[no].text)
            shared = len(nums & set(number_tokens(text)))
            ratio, _ = best_window(claim.quote, text)
            if shared or ratio:
                scored.append((shared, ratio, r_i, k))
    scored.sort(key=lambda s: (-s[0], -s[1], s[2], s[3]))
    windows: list[list[Line]] = []
    used: set[int] = set()
    for _, _, r_i, k in scored:
        if r_i in used:
            continue
        used.add(r_i)
        nos = runs[r_i].line_nos
        lo = max(0, min(k - REQUOTE_WINDOW_LINES // 2, len(nos) - REQUOTE_WINDOW_LINES))
        windows.append([by_no[n] for n in nos[lo : lo + REQUOTE_WINDOW_LINES]])
        if len(windows) == REQUOTE_WINDOWS:
            break
    return windows


_REQUOTE_RULES = (
    "Each CLAIM below comes from a Slovak TV debate, but its QUOTE does not match "
    "the transcript. Find where the speaker says what the claim states in that "
    "claim's WINDOWS and copy those words exactly: same words, same order, no "
    "paraphrase, nothing added or left out. The excerpt may run across "
    "consecutive lines of one window; join them with a space and leave out "
    "labels and timestamps. Copy from one window only. If no window contains "
    'the claim, the excerpt is "none".\n'
)


def build_requote_prompt(claims: list[ExtractedClaim], windows: dict[int, list[list[Line]]]) -> str:
    blocks = []
    for c in claims:
        shown = "\n".join(
            f"WINDOW {k}:\n{format_lines(w).rstrip()}" for k, w in enumerate(windows[c.id], 1)
        )
        blocks.append(f"CLAIM {c.id} ({c.speaker}): {c.claim}\nQUOTE: {c.quote}\n{shown}")
    return f"{_REQUOTE_RULES}\n" + "\n\n".join(blocks)


def _apply(claim: ExtractedClaim, g: Grounding) -> None:
    claim.quote = g.text
    claim.quote_lines = list(g.line_nos)
    claim.grounding = g.kind.value


def _removal_note(claim: ExtractedClaim, miss: GroundingMiss) -> str:
    why = {
        MissReason.SHORT: "quote is too short to locate",
        MissReason.NOTHING: f"quote matches nothing said by {claim.speaker}",
        MissReason.OTHER_SPEAKER: f"quote matches only {miss.other_speaker}'s words",
        MissReason.SPAN: f"quote parts are more than {MAX_PARTS_SPAN_S} s apart",
    }[miss.reason]
    return f'Removed claim #{claim.id} before checking: {why}: "{claim.claim[:120]}"'


def ground_claims(
    claims: list[ExtractedClaim],
    lines: list[Line],
    *,
    requote_llm: Callable[[str], RequoteBatch],
) -> tuple[list[ExtractedClaim], list[str]]:
    """Replace each claim's quote with the transcript's own words; drop claims that have none.

    Runs before selection, so a removed claim is never checked. Claims that do
    not ground get one batched requote call; a returned excerpt must ground
    again. If the call fails, every ungrounded claim is dropped.
    """
    notes: list[str] = []
    misses: dict[int, GroundingMiss] = {}
    for c in claims:
        c.quote_lines, c.grounding, c.quote_extracted = [], "", ""
        found = explain_quote(c.quote, lines, c.speaker)
        if isinstance(found, Grounding):
            _apply(c, found)
        else:
            misses[c.id] = found
    failed = [c for c in claims if c.id in misses]
    excerpts: dict[int, str] = {}
    if failed:
        runs = speaker_runs(lines)
        windows = {c.id: candidate_windows(c, lines, runs) for c in failed}
        asked = [c for c in failed if windows[c.id]]
        if asked:
            try:
                batch = requote_llm(build_requote_prompt(asked, windows))
                excerpts = {it.claim_id: it.excerpt.strip() for it in batch.items}
            except Exception as exc:  # noqa: BLE001 - ungrounded claims are dropped, the run goes on
                notes.append(
                    (
                        f"Requote call failed ({exc}); {len(failed)} ungrounded claim(s) "
                        "removed before checking"
                    )[:300]
                )
    for c in failed:
        excerpt = excerpts.get(c.id, "")
        g = ground_quote(excerpt, lines, c.speaker) if excerpt.casefold() not in ("", "none") else None
        if g is None:
            notes.append(_removal_note(c, misses[c.id]))
            continue
        notes.append(f'Requoted claim #{c.id}: "{c.quote[:120]}" -> "{g.text[:120]}"')
        c.quote_extracted = c.quote
        g.kind = GroundingKind.REQUOTED
        _apply(c, g)
    kept = [c for c in claims if c.quote_lines]
    counts = Counter(c.grounding for c in kept)
    joined = ", ".join(
        f"#{c.id} ({len(c.quote_lines)} lines)" for c in kept if c.grounding == GroundingKind.JOINED.value
    )
    summary = (
        "Quote grounding: "
        + ", ".join(f"{counts[k.value]} {k.value}" for k in GroundingKind)
        + f", {len(claims) - len(kept)} removed before checking"
        + (f"; joined {joined}" if joined else "")
    )
    return kept, [summary, *notes]


def default_requote_llm(settings: Settings) -> Callable[[str], RequoteBatch]:
    from src.llm import generate_json

    model = settings.judge_model or settings.gemini_model
    return lambda prompt: generate_json(prompt, RequoteBatch, settings, label="requote", model=model)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_grounding.py -q` — PASS.
Run: `.venv/bin/python -c "import src.grounding, src.validation, src.agents"` — no import cycle.
Run: `.venv/bin/python -m pytest -q` — all green.

- [ ] **Step 5: Commit**

```bash
git add src/grounding.py tests/test_grounding.py
git commit -m "feat: ground extracted claims before selection with one requote call"
```

---

### Task 6: `validate_facts` on lines (`src/validation.py`)

**Files:**
- Modify: `src/validation.py` (imports, `MIN_QUOTE_LEN`, `_ELLIPSIS_RE`, `validate_facts`, `validate_report`)
- Test: `tests/test_validation.py`

**Interfaces:**
- Consumes: `ground_quote`, `MIN_QUOTE_LEN`, `ELLIPSIS_RE` (Task 2); `VerifiedFact.quote_lines` (Task 4).
- Produces:
  - `validate_facts(facts: list[VerifiedFact], lines: list[Line]) -> tuple[list[VerifiedFact], list[str]]`
  - `validate_report(report, transcript, url_checker=url_reachable, allowed_urls=None, *, lines: list[Line] | None = None) -> AnalysisReport` — `lines` defaults to `parse_lines(transcript)`; evidence lists keep the transcript string.

- [ ] **Step 1: Write the failing tests**

In `tests/test_validation.py`, add `from src.transcript_lines import parse_lines` to the imports. In `class TestValidateFacts`, change every `validate_facts([...], transcript)` call to `validate_facts([...], parse_lines(transcript))` (4 calls). Append:

```python
ADJACENT = (
    "Michal Šimečka [11:42]: pretože od apríla ste nebol\n"
    "Michal Šimečka [11:46]: (cez seba) na zasadnutí európskych ministrov zahraničných vecí\n"
    "Braňo Král [11:50]: Pán Blanár, môžete reagovať.\n"
)
ADJ_QUOTE = "od apríla ste nebol na zasadnutí európskych ministrov"


class TestValidateFactsOnLines:
    def test_quote_across_adjacent_lines_is_kept(self) -> None:
        fact = make_fact("c", ADJ_QUOTE)
        kept, notes = validate_facts([fact], parse_lines(ADJACENT))
        assert kept == [fact] and notes == []

    def test_quote_on_its_recorded_lines_is_kept(self) -> None:
        fact = make_fact("c", ADJ_QUOTE)
        fact.speaker, fact.quote_lines = "Michal Šimečka", [0, 1]
        kept, _ = validate_facts([fact], parse_lines(ADJACENT))
        assert kept == [fact]

    def test_quote_no_longer_on_its_recorded_lines_is_dropped(self) -> None:
        fact = make_fact("c", ADJ_QUOTE)
        fact.speaker, fact.quote_lines = "Michal Šimečka", [2]
        kept, notes = validate_facts([fact], parse_lines(ADJACENT))
        assert kept == []
        assert "Removed ungrounded/hallucinated claim" in notes[0]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_validation.py -q`
Expected: FAIL (`validate_facts` treats the list as a string / `quote_lines` ignored).

- [ ] **Step 3: Implement**

In `src/validation.py`:

Replace the imports block's `src` lines with:

```python
from src.agents import AnalysisReport, Verdict, VerifiedFact
from src.correction import negation_flip, number_tokens
from src.grounding import ELLIPSIS_RE as _ELLIPSIS_RE
from src.grounding import MIN_QUOTE_LEN, ground_quote
from src.report_models import EditResult, EditType
from src.transcript_lines import Line, parse_lines
```

Delete the local `_ELLIPSIS_RE = ...` line and the local `MIN_QUOTE_LEN = 8` line.

Replace `validate_facts`:

```python
def validate_facts(
    facts: list[VerifiedFact], lines: list[Line]
) -> tuple[list[VerifiedFact], list[str]]:
    """Drop facts whose supporting quote cannot be found in the transcript.

    A fact with `quote_lines` must still ground on exactly those lines, which
    catches a checker that rewrote the quote. Older facts are searched in every
    speaker's runs: whether the right speaker said it is `enforce_attribution`'s
    question, answered by a downgrade, not a removal.

    Facts without a `quote` at all are kept (older/legacy data) but flagged so
    they're visibly weaker evidence, without discarding useful reports.
    """
    kept: list[VerifiedFact] = []
    notes: list[str] = []
    for fact in facts:
        quote = (fact.quote or "").strip()
        if not quote:
            notes.append(
                f"Fact has no supporting quote (unverifiable): \"{fact.claim[:120]}\""
            )
            kept.append(fact)
            continue
        within = set(fact.quote_lines) if fact.quote_lines else None
        speaker = fact.speaker if fact.quote_lines else None
        if len(normalize(quote)) < MIN_QUOTE_LEN or ground_quote(
            quote, lines, speaker, within=within
        ):
            kept.append(fact)
        else:
            notes.append(
                "Removed ungrounded/hallucinated claim (quote not found in "
                f'transcript): "{fact.claim[:160]}"'
            )
    return kept, notes
```

Change the `validate_report` signature and first line:

```python
def validate_report(
    report: AnalysisReport,
    transcript: str,
    url_checker: Callable[[str], bool | None] = url_reachable,
    allowed_urls: set[str] | None = None,
    *,
    lines: list[Line] | None = None,
) -> AnalysisReport:
    """Strip hallucinated facts/evidence/sources from `report` before it's shipped."""
    kept_facts, fact_notes = validate_facts(
        report.facts, lines if lines is not None else parse_lines(transcript)
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_validation.py -q` — PASS (the Zelenskyy fabrication must stay below 0.80; if `test_hallucinated_fact_is_dropped` fails, stop and report the ratio, do not lower `GROUND_MIN_RATIO`).
Run: `.venv/bin/python -m pytest -q` — all green.

- [ ] **Step 5: Commit**

```bash
git add src/validation.py tests/test_validation.py
git commit -m "feat: validate facts against their grounded lines"
```

---

### Task 7: `enforce_attribution` and decisive edits (`src/validation.py`)

**Files:**
- Modify: `src/validation.py` (replace `_capitalised`, `_edit_is_risky`, `enforce_accusation_support`, `_ACCUSATION`)
- Test: `tests/test_accusation_guard.py`, `tests/test_wiring_helpers.py`

**Interfaces:**
- Consumes: `ground_quote`, `Grounding` (Task 2); `Line.raw_speaker`, `Line.edit_spans`, `spans_overlap` (Task 3); `speaker_runs`, `strip_markers` (Task 1); `VerifiedFact.quote_lines`, `grounding` (Task 4).
- Produces:
  - `best_window(quote: str, text: str, size: int | None = None) -> tuple[float, str]` — `size` overrides the window length in raw whitespace tokens (default: the quote's normalized word count, as today).
  - `raw_quote_support` scores each part with windows of n, n−1 and n+1 raw tokens and keeps the best. Needed because a raw token like `48-tisíc.` normalizes to two words: the n-token window then drags in a neighbour and the postal-vote part scores 0.84 (< 0.85); the (n−1)-token window scores 1.0 (verified while planning).
  - `edit_decides_quote(result: EditResult, line: Line, risky_words: set[str]) -> bool`
  - `enforce_attribution(facts: list[VerifiedFact], corrected_lines: list[Line], raw_lines: list[Line], log: list[EditResult], risky_words: set[str] | None = None) -> list[str]` — same arguments as the old `enforce_accusation_support`. Sets `quote_raw`, `timestamp`, `transcript_edits`, `quote_lines` (and `grounding` when empty) on every grounded fact; downgrades every verdict except Unverified and Contested.
  - `enforce_accusation_support` no longer exists.

- [ ] **Step 1: Rewrite and add the tests**

In `tests/test_accusation_guard.py`:

1. Module docstring: `"""Offline tests: no verdict rests on a corrected, cross-talk-only or misattributed quote."""`
2. Import: `from src.validation import enforce_attribution` (replace `enforce_accusation_support`); `_run` returns `enforce_attribution([fact], CORRECTED, RAW, LOG)`.
3. `_run_on` gains `allowed: set[str] | None = None` and calls `apply_corrections(raw, edits or [], allowed or set(), SPEAKERS)` then `enforce_attribution([fact], corrected, raw, log, risky_words=risky_words)`.
4. Replace these tests in place:

```python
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


def test_true_verdict_on_another_speakers_line_is_downgraded() -> None:
    fact = _fact("Marián Viskupič", "zvýšenie výživného zo 40 na 135 eur", Verdict.TRUE)
    notes = _run(fact)
    assert fact.verdict == Verdict.UNVERIFIED
    assert "priradenie" in notes[0]
```

In `test_llm_invented_code_fields_are_overwritten`, change the last assert to `assert ok.transcript_edits == [1]`.

In `test_short_quote_is_not_annotated_from_arbitrary_lines`, replace the `true_fact` block with:

```python
    true_fact = _fact("Erik Tomáš", "eur", Verdict.TRUE)
    notes = _run(true_fact)
    assert true_fact.verdict == Verdict.UNVERIFIED and "krátka" in notes[0]
    assert (true_fact.quote_raw, true_fact.timestamp, true_fact.transcript_edits) == ("", "", [])
```

Replace `test_quote_from_the_first_half_of_a_split_line_is_downgraded` with:

```python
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
```

In `test_spelling_edit_changing_a_capitalised_word_is_risky`, call
`notes = _run_on(text, fact, edits, risky_words={"fico"})` and add above it:
`# In a real run name_words() supplies "fico" from the roster and briefing.`

Append the new tests:

```python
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
```

In `tests/test_wiring_helpers.py`, replace the import with `from src.validation import enforce_attribution` and both calls `enforce_accusation_support(` with `enforce_attribution(`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_accusation_guard.py tests/test_wiring_helpers.py -q`
Expected: FAIL with `ImportError: cannot import name 'enforce_attribution'`.

- [ ] **Step 3: Implement**

In `src/validation.py`, the `src` imports become (replacing the Task 6 lines of the same modules):

```python
from src.agents import AnalysisReport, Verdict, VerifiedFact
from src.correction import negation_flip, number_tokens, spans_overlap
from src.grounding import ELLIPSIS_RE as _ELLIPSIS_RE
from src.grounding import MIN_QUOTE_LEN, Grounding, ground_quote
from src.report_models import EditResult, EditType
from src.transcript_lines import Line, parse_lines, speaker_runs, strip_markers
```

Delete `_ACCUSATION`, `_capitalised`, `_edit_is_risky` and `enforce_accusation_support`. Add, after `_contains_run`/`name_words`:

```python
_UNJUDGED = (Verdict.UNVERIFIED, Verdict.CONTESTED)


def edit_decides_quote(result: EditResult, line: Line, risky_words: set[str]) -> bool:
    """True when refusing this applied edit would change who said the quote or what it asserts.

    A split decides only when it gave the words to another speaker than the raw
    line's. A case-only change decides only when a name changes the case of its
    first letter ('hlas' to 'Hlas'). Any other change decides only when a name
    appears or disappears; a proper-noun edit that changes words always does.
    """
    edit = result.edit
    if edit.type == EditType.SPLIT_TURN:
        return line.raw_speaker is not None and line.speaker != line.raw_speaker
    before, after = _WORD_RE.findall(edit.before), _WORD_RE.findall(edit.after)
    cb = Counter(w.casefold() for w in before)
    ca = Counter(w.casefold() for w in after)
    if cb == ca:
        return any(
            b.casefold() in risky_words and b[:1].isupper() != a[:1].isupper()
            for b, a in zip(before, after)
        )
    if edit.type == EditType.PROPER_NOUN:
        return True
    return bool(set((cb - ca) + (ca - cb)) & risky_words)


def _touching_edits(
    g: Grounding, by_no: dict[int, Line], applied: dict[int, EditResult]
) -> list[int]:
    """Applied edits behind the quote: the cuts at its segments' ends and edits inside its words."""
    ids: set[int] = set()
    for no in g.line_nos:
        ln = by_no[no]
        for eid in ln.edit_ids:
            if eid not in applied:
                continue
            if applied[eid].edit.type == EditType.SPLIT_TURN or (
                eid in ln.edit_spans and spans_overlap(ln.edit_spans[eid], g.spans[no])
            ):
                ids.add(eid)
    return sorted(ids)


def enforce_attribution(
    facts: list[VerifiedFact],
    corrected_lines: list[Line],
    raw_lines: list[Line],
    log: list[EditResult],
    risky_words: set[str] | None = None,
) -> list[str]:
    """Annotate every fact with its grounded lines and raw ASR window; downgrade any
    checked verdict, True included, whose quote is too short, misattributed, made
    only of isolated cross-talk, loosely quoted, or decided by a transcript edit."""
    notes: list[str] = []
    risky = risky_words or set()
    applied = {r.id: r for r in log if r.applied}
    by_no = {ln.no: ln for ln in corrected_lines}
    floor = {no: run.clean for run in speaker_runs(corrected_lines) for no in run.line_nos}
    for fact in facts:
        # These fields are code-owned; never trust values the LLM put in its output.
        fact.quote_raw = ""
        fact.timestamp = ""
        fact.transcript_edits = []
        judged = fact.verdict not in _UNJUDGED
        if len(normalize(fact.quote)) < MIN_QUOTE_LEN:
            if judged:
                _downgrade(fact, "citácia je príliš krátka na overenie", notes)
            continue
        within = set(fact.quote_lines) if fact.quote_lines else None
        g = ground_quote(fact.quote, corrected_lines, fact.speaker, within=within)
        if g is None:
            if judged:
                _downgrade(fact, "nepotvrdené priradenie rečníka", notes)
            continue
        hit = [by_no[no] for no in g.line_nos]
        fact.quote_lines = list(g.line_nos)
        fact.grounding = fact.grounding or g.kind.value
        fact.timestamp = hit[0].ts
        raw_nos = dict.fromkeys(
            ln.raw_no for ln in hit if ln.raw_no is not None and ln.raw_no < len(raw_lines)
        )
        raw_text = "\n".join(strip_markers(raw_lines[i].text) for i in raw_nos)
        similarity, window = raw_quote_support(fact.quote, raw_text)
        fact.quote_raw = window
        fact.transcript_edits = _touching_edits(g, by_no, applied)
        if not judged:
            continue
        touched = set(fact.transcript_edits)
        if not any(floor.get(no, True) for no in g.line_nos):
            _downgrade(fact, "citácia len z prekrývajúcej sa reči", notes)
        elif similarity < RAW_MIN_SIMILARITY:
            _downgrade(fact, "citácia sa nezhoduje s pôvodným prepisom", notes)
        elif not _contains_run(number_tokens(window), number_tokens(fact.quote)) or (
            negation_flip(fact.quote, window)
        ):
            _downgrade(fact, "číslo alebo zápor v citácii chýba v pôvodnom prepise", notes)
        elif any(
            edit_decides_quote(applied[i], ln, risky)
            for ln in hit
            for i in ln.edit_ids
            if i in touched
        ):
            _downgrade(fact, "verdikt závisí od opravy prepisu", notes)
    return notes
```

In `best_window`, add the `size` parameter and use it for `n`:

```python
def best_window(quote: str, text: str, size: int | None = None) -> tuple[float, str]:
    """Most similar run of words in `text`, as long as the quote (ratio, original words).

    `size` sets the window length in whitespace tokens of `text` instead.
    """
    q = normalize(quote)
    toks = (text or "").split()
    if not q or not toks:
        return 0.0, ""
    n = size or len(q.split())
```

(the rest of the body is unchanged). Replace `raw_quote_support`:

```python
def raw_quote_support(quote: str, raw_text: str) -> tuple[float, str]:
    """Similarity of a (possibly ellipsis-joined) quote to the raw ASR text.

    A raw token such as '48-tisíc.' holds two quote words, so each part also
    tries windows one token shorter and longer than its word count.
    """
    parts = [p for p in _ELLIPSIS_RE.split(quote) if len(normalize(p)) >= MIN_QUOTE_LEN]
    scored = []
    for p in parts or [quote]:
        n = len(normalize(p).split())
        sizes = dict.fromkeys((n, max(1, n - 1), n + 1))
        scored.append(max((best_window(p, raw_text, size=k) for k in sizes), key=lambda s: s[0]))
    return min(s for s, _ in scored), " … ".join(w for _, w in scored)
```

`max` keeps the first of equal scores, so the n-token window wins ties and today's `quote_raw` values stay as they are.

Keep `_downgrade`, `_contains_run`, `name_words` unchanged.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_accusation_guard.py tests/test_wiring_helpers.py -q` — PASS.
Run: `rg -n "enforce_accusation_support|_edit_is_risky" src tests` — only `src/agents.py` (fixed in Task 8).
Run: `.venv/bin/python -m pytest -q` — all green.

- [ ] **Step 5: Commit**

```bash
git add src/validation.py tests/test_accusation_guard.py tests/test_wiring_helpers.py
git commit -m "feat: attribution guard for every verdict, counting only decisive edits"
```

---

### Task 8: Wire grounding and the guard into `run_analysis` (`src/agents.py`)

**Files:**
- Modify: `src/agents.py:2235-2290` (after extraction, selection) and `:2360-2380` (validation and guard)
- Test: `tests/test_wiring_helpers.py`

**Interfaces:**
- Consumes: `ground_claims`, `default_requote_llm` (Task 5); `canonical_speaker` from `src.speakers`; `validate_report(..., lines=)` (Task 6); `enforce_attribution` (Task 7).
- Produces: pipeline order extraction → canonical claim speakers → `ground_claims` → selection → interpretation → checking → `validate_report(lines=working_lines)` → `enforce_attribution`.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_wiring_helpers.py`:

```python
def test_run_analysis_grounds_claims_before_selection_and_guards_every_verdict() -> None:
    import inspect

    from src import agents

    source = inspect.getsource(agents.run_analysis)
    grounding = source.index("ground_claims(")
    assert grounding < source.index("select_claims(")
    assert grounding < source.index("select_top_claims(")
    assert source.index("canonical_speaker(c.speaker, roster)") < grounding
    assert "validate_report(report, working, lines=working_lines" in source
    assert "enforce_attribution(" in source
    assert "enforce_accusation_support" not in source
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_wiring_helpers.py -q`
Expected: FAIL with `ValueError: substring not found`.

- [ ] **Step 3: Implement**

In `run_analysis`, right after

```python
    if extracted:
        # The extractor sees these fields in its schema; only code may fill them.
        clear_interpretation(extracted.claims)
```

insert:

```python
    grounded_claims: list[ExtractedClaim] = []
    if extracted and extracted.claims:
        from src.grounding import default_requote_llm, ground_claims
        from src.speakers import canonical_speaker

        roster = [e.name for e in smap.entries]
        for c in extracted.claims:
            # Grounding matches the claim's speaker against line labels exactly.
            c.speaker = canonical_speaker(c.speaker, roster) or c.speaker
        grounded_claims, grounding_notes = ground_claims(
            extracted.claims, working_lines, requote_llm=default_requote_llm(settings)
        )
        pipeline_notes.extend(grounding_notes)
```

Replace the selection block:

```python
    kept_claims: list[ExtractedClaim] = []
    if extracted and extracted.claims:
        if briefing is not None:
            from src.selection import select_claims

            kept_claims, cap_notes = select_claims(
                extracted.claims,
                ...
            )
        else:
            kept_claims, cap_notes = select_top_claims(extracted, min(settings.max_claims, 30))
        pipeline_notes.extend(cap_notes)
        logger.info(
            "Extracted %d claims, keeping %d (max_claims=%d)",
            len(extracted.claims),
            len(kept_claims),
            settings.max_claims,
        )
    else:
        pipeline_notes.append("Extraction produced no claims; facts will be empty.")
```

with:

```python
    kept_claims: list[ExtractedClaim] = []
    if grounded_claims:
        if briefing is not None:
            from src.selection import select_claims

            kept_claims, cap_notes = select_claims(
                grounded_claims,
                threshold=settings.consequence_threshold,
                floor_per_speaker=settings.claims_floor_per_speaker,
                fuse=settings.max_claims,
            )
        else:
            kept_claims, cap_notes = select_top_claims(
                ExtractedClaims(claims=grounded_claims), min(settings.max_claims, 30)
            )
        pipeline_notes.extend(cap_notes)
        logger.info(
            "Extracted %d claims, grounded %d, keeping %d (max_claims=%d)",
            len(extracted.claims),
            len(grounded_claims),
            len(kept_claims),
            settings.max_claims,
        )
    elif extracted and extracted.claims:
        pipeline_notes.append("Quote grounding removed every extracted claim; facts will be empty.")
    else:
        pipeline_notes.append("Extraction produced no claims; facts will be empty.")
```

Replace the validation block:

```python
    from src.validation import enforce_accusation_support, name_words, validate_report
    ...
    report = validate_report(report, working, allowed_urls=seen_urls)
    # Speakers are already canonical here, which the guard needs: it matches
    # a fact's speaker against the transcript line labels exactly.
    accusation_notes = enforce_accusation_support(
        report.facts,
        working_lines,
        parse_lines(named),
        outcome.log,
        risky_words=name_words(_allowed_names(smap, briefing)),
    )
    report.critic_notes = [*report.critic_notes, *accusation_notes]
```

with:

```python
    from src.validation import enforce_attribution, name_words, validate_report
    ...
    report = validate_report(report, working, lines=working_lines, allowed_urls=seen_urls)
    # Speakers are already canonical here, which the guard needs: it matches
    # a fact's speaker against the transcript line labels exactly.
    attribution_notes = enforce_attribution(
        report.facts,
        working_lines,
        parse_lines(named),
        outcome.log,
        risky_words=name_words(_allowed_names(smap, briefing)),
    )
    report.critic_notes = [*report.critic_notes, *attribution_notes]
```

(Keep the `split_packed_quotes` lines between the import and `validate_report` unchanged; `tests/test_packed_quotes.py` checks that order and matches `"report = validate_report("`.)

The claim funnel keeps `extracted.claims`; claims removed by grounding count under `dropped_by_selection`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_wiring_helpers.py tests/test_packed_quotes.py -q` — PASS.
Run: `rg -n "enforce_accusation_support" src tests` — no hits.
Run: `.venv/bin/python -m pytest -q` — all green.

- [ ] **Step 5: Commit**

```bash
git add src/agents.py tests/test_wiring_helpers.py
git commit -m "feat: ground claims before selection and run the attribution guard"
```

---

### Task 9: Offline `guard-replay` (`src/eval.py`)

**Files:**
- Modify: `src/eval.py` (helpers before `@click.group()`, command before `if __name__`)
- Test: `tests/test_guard_replay.py` (create)

**Interfaces:**
- Consumes: `enforce_attribution`, `name_words` (`src.validation`); `apply_corrections` (`src.correction`); `apply_speaker_map`, `CLIP_NAME` (`src.speakers`); `_allowed_names` (`src.agents`); `SpeakerMap`, `EditResult` (`src.report_models`); `DebateBriefing`; `parse_lines`, `format_lines`.
- Produces:
  - `GUARD_REASONS: tuple[str, ...]` (the six Slovak reasons)
  - `guard_originals(notes: list[str]) -> dict[str, str]` — claim prefix (≤120 chars) → verdict value before an attribution downgrade; notes with other reasons are ignored.
  - `episode_lines(ep: str, payload: dict, transcripts_dir: Path) -> tuple[list[Line], list[Line], list[EditResult], set[str], bool | None]` — raw lines (speaker map applied), corrected lines rebuilt with provenance, log, risky words, and whether the rebuilt text equals `<ep>.corrected.txt` (None when that file is missing).
  - `guard_replay(ep: str, reports_dir: Path, transcripts_dir: Path) -> dict` with keys `episode`, `transcript_matches`, `changes`, `true_downgrades`, `edit_downgrades`, `notes`.
  - CLI: `python -m src.eval guard-replay [--only EP ...] [--reports DIR] [--transcripts DIR] [--out FILE]`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_guard_replay.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_guard_replay.py -q`
Expected: FAIL with `ImportError: cannot import name 'guard_originals'`.

- [ ] **Step 3: Implement**

In `src/eval.py`, add to the module docstring after the first example:

```
    python -m src.eval guard-replay --only 617000

Re-runs the attribution guard on stored reports without any LLM call.
```

Add before `@click.group()`:

```python
GUARD_REASONS = (
    "citácia je príliš krátka na overenie",
    "nepotvrdené priradenie rečníka",
    "citácia len z prekrývajúcej sa reči",
    "citácia sa nezhoduje s pôvodným prepisom",
    "verdikt závisí od opravy prepisu",
    "číslo alebo zápor v citácii chýba v pôvodnom prepise",
)
_DOWNGRADE_NOTE = re.compile(r'^Downgraded (\w+)->Unverified \((.+?)\): "(.*)"$', re.DOTALL)


def guard_originals(notes: list[str]) -> dict[str, str]:
    """Claim prefix -> verdict before the attribution guard downgraded it."""
    out: dict[str, str] = {}
    for note in notes:
        m = _DOWNGRADE_NOTE.match(note)
        if m and m.group(2) in GUARD_REASONS:
            out.setdefault(m.group(3), m.group(1))
    return out


def episode_lines(ep: str, payload: dict, transcripts_dir: Path):
    """Raw and corrected lines as the pipeline saw them, rebuilt from the stored edits."""
    from src.agents import _allowed_names
    from src.briefing import DebateBriefing
    from src.correction import apply_corrections
    from src.report_models import EditResult, SpeakerMap
    from src.speakers import CLIP_NAME, apply_speaker_map
    from src.transcript_lines import format_lines, parse_lines
    from src.validation import name_words

    smap = SpeakerMap.model_validate(payload["speaker_map"])
    briefing = DebateBriefing.model_validate(payload["briefing"]) if payload.get("briefing") else None
    named = apply_speaker_map((transcripts_dir / f"{ep}.txt").read_text(encoding="utf-8"), smap)
    raw = parse_lines(named)
    stored = [
        EditResult.model_validate(x)
        for x in json.loads((transcripts_dir / f"{ep}.corrections.json").read_text(encoding="utf-8"))
    ]
    names = _allowed_names(smap, briefing)
    corrected, log = apply_corrections(
        raw,
        [r.edit for r in stored],
        names,
        {e.name for e in smap.entries},
        tail_owners={smap.moderator() or "Moderátor", CLIP_NAME},
    )
    cpath = transcripts_dir / f"{ep}.corrected.txt"
    matches = (
        format_lines(corrected) == cpath.read_text(encoding="utf-8").strip() + "\n"
        if cpath.exists()
        else None
    )
    return raw, corrected, log, name_words(names), matches


def guard_replay(ep: str, reports_dir: Path, transcripts_dir: Path) -> dict:
    """Undo attribution downgrades on a stored report, run the guard again, list what changed."""
    from src.validation import enforce_attribution

    payload = json.loads((reports_dir / f"{ep}.json").read_text(encoding="utf-8"))
    facts = [VerifiedFact.model_validate(f) for f in payload.get("facts", [])]
    stored = [f.verdict for f in facts]
    originals = guard_originals(payload.get("critic_notes", []))
    for f in facts:
        orig = originals.get(f.claim[:120])
        if f.verdict == Verdict.UNVERIFIED and orig:
            f.verdict = Verdict(orig)
            for reason in GUARD_REASONS:
                f.rationale = f.rationale.removesuffix(f" [{reason}]").removesuffix(f"[{reason}]")
    restored = [f.verdict for f in facts]
    raw, corrected, log, risky, matches = episode_lines(ep, payload, transcripts_dir)
    notes = enforce_attribution(facts, corrected, raw, log, risky_words=risky)
    reasons = {m.group(3): m.group(2) for n in notes if (m := _DOWNGRADE_NOTE.match(n))}
    applied = {r.id: r for r in log if r.applied}

    def row(i: int, f: VerifiedFact) -> dict:
        return {
            "index": i,
            "speaker": f.speaker,
            "claim": f.claim[:120],
            "stored": stored[i].value,
            "original": restored[i].value,
            "replayed": f.verdict.value,
            "reason": reasons.get(f.claim[:120], ""),
        }

    changes = [row(i, f) for i, f in enumerate(facts) if f.verdict != stored[i]]
    true_downgrades = [
        row(i, f)
        for i, f in enumerate(facts)
        if restored[i] == Verdict.TRUE and f.verdict == Verdict.UNVERIFIED
    ]
    edit_downgrades = [
        {
            **row(i, f),
            "edits": [
                f"#{e} {applied[e].edit.type.value}: {applied[e].edit.before!r} -> "
                f"{applied[e].edit.after or applied[e].edit.new_speaker!r}"
                for e in f.transcript_edits
            ],
        }
        for i, f in enumerate(facts)
        if reasons.get(f.claim[:120]) == "verdikt závisí od opravy prepisu"
    ]
    return {
        "episode": ep,
        "transcript_matches": matches,
        "changes": changes,
        "true_downgrades": true_downgrades,
        "edit_downgrades": edit_downgrades,
        "notes": notes,
    }
```

Add before `if __name__ == "__main__":`:

```python
@cli.command("guard-replay")
@click.option("--reports", "reports_dir", type=click.Path(path_type=Path, exists=True), default=Path("data/reports"))
@click.option("--transcripts", "transcripts_dir", type=click.Path(path_type=Path, exists=True), default=Path("data/transcripts"))
@click.option("--out", "out_path", type=click.Path(path_type=Path), default=Path("data/eval/guard_replay.json"))
@click.option("--only", multiple=True, help="Episode id(s); default every report with a raw transcript and corrections.")
def guard_replay_cmd(reports_dir: Path, transcripts_dir: Path, out_path: Path, only: tuple[str, ...]) -> None:
    """Re-run the attribution guard on stored reports (no LLM) and print changed verdicts."""
    eps = list(only) or sorted(
        p.stem
        for p in reports_dir.glob("*.json")
        if (transcripts_dir / f"{p.stem}.txt").exists()
        and (transcripts_dir / f"{p.stem}.corrections.json").exists()
    )
    results = []
    for ep in eps:
        payload = json.loads((reports_dir / f"{ep}.json").read_text(encoding="utf-8"))
        if not payload.get("speaker_map"):
            click.echo(f"== {ep}: skipped (no speaker map)")
            continue
        res = guard_replay(ep, reports_dir, transcripts_dir)
        results.append(res)
        click.echo(
            f"== {ep}: {len(res['changes'])} changed, "
            f"{len(res['edit_downgrades'])} edit downgrades left, "
            f"{len(res['true_downgrades'])} True -> Unverified"
        )
        if res["transcript_matches"] is False:
            click.echo("  ! rebuilt transcript differs from the stored .corrected.txt")
        for c in res["changes"]:
            click.echo(
                f"  #{c['index']} {c['speaker']}: {c['stored']} -> {c['replayed']} "
                f"({c['reason'] or 'kept'}) {c['claim'][:80]}"
            )
        for d in res["edit_downgrades"]:
            click.echo(f"  edit downgrade #{d['index']}: " + "; ".join(d["edits"]))
        for t in res["true_downgrades"]:
            click.echo(f"  TRUE -> Unverified #{t['index']} ({t['reason']}): {t['claim'][:80]}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    click.echo(f"Written: {out_path}")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_guard_replay.py -q` — PASS.
Run: `.venv/bin/python -m pytest -q` — all green.

- [ ] **Step 5: Commit**

```bash
git add src/eval.py tests/test_guard_replay.py
git commit -m "feat: offline guard-replay over stored reports"
```

---

### Task 10: Offline acceptance and live rerun

No code unless a criterion fails. If one fails, stop, report the numbers and the failing facts, and do not tune constants without the user's approval.

**Files:**
- Output: `data/eval/guard_replay.json` (not committed; `data/eval/` is untracked)

- [ ] **Step 1: Full suite**

Run: `.venv/bin/python -m pytest -q`
Expected: all passed, at least 485 + the new tests, 0 failed.

- [ ] **Step 2: Replay the ten stored episodes**

Run:

```bash
.venv/bin/python -m src.eval guard-replay \
  --only 628197 --only d9OlQlzRbf4 --only 629515 --only La4bbrF2xPE --only ahTOY653XYc \
  --only 617000 --only FwAsKj4EtME --only 2Tff9TsvblA --only 625729 --only kY3l9NRgLg4
```

Check, from the output and `data/eval/guard_replay.json`:

- No episode prints `rebuilt transcript differs` (planning check: 617000, d9OlQlzRbf4, 628197, La4bbrF2xPE, ahTOY653XYc rebuild byte-identical).
- `617000`: `edit downgrades left` ≤ 2, and each listed edit lies inside the quote (read the `edits` strings against the fact's quote).
- `d9OlQlzRbf4`: the postal-vote claim (`V parlamentných voľbách (v roku 2023) požiadalo o voľbu poštou 73 000 voličov…`) replays as `Misleading`.
- `La4bbrF2xPE`: the Financial Times claim (`Podľa denníka Financial Times chce Nemecko…`, 58:42) keeps its original verdict.
- Collect every `TRUE -> Unverified` line across episodes into the hand-off message; a person reviews that list before merge.

- [ ] **Step 3: Live rerun (costs LLM calls; needs the user's go-ahead and episode URLs)**

For each of `d9OlQlzRbf4`, `617000`, `628197`, with the date from `data/reports/<ep>.json` field `debate_date`:

```bash
.venv/bin/python main.py --url "<episode url>" \
  --transcript data/transcripts/<ep>.txt --episode-id <ep> --debate-date <YYYY-MM-DD>
```

Check in the new `data/reports/<ep>.json`:

- `d9OlQlzRbf4`: facts include the Šimečka 11:42 claim (Moskva / zasadnutia ministrov) and the 0,3 growth claim.
- `628197`: at most 3 `Removed claim #… before checking:` notes, each with a reason.
- Every fact has a non-empty `quote_lines`:
  `.venv/bin/python -c "import json,sys; r=json.load(open('data/reports/<ep>.json')); print([i for i,f in enumerate(r['facts']) if not f.get('quote_lines')])"` prints `[]`.

- [ ] **Step 4: Report**

Hand off: suite count, replay numbers per criterion, the True → Unverified list, live rerun results (or "not run, awaiting go-ahead").
