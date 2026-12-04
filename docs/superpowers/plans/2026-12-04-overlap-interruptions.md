# Overlap Interruptions Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Publish an interruption count built from `(cez seba)` crosstalk lines, without backchannel, with floor takeovers and a moderator-by-guest breakdown, while transcripts without markers behave exactly as today.

**Architecture:** A new pure function `overlap_entries(lines)` in `src/scoring.py` turns maximal runs of crosstalk lines into `OverlapEntry` items (entrant, holder, words, took_floor, ts). `transcript_speaker_stats` picks overlap mode when any debate line carries a crosstalk marker, otherwise keeps the punctuation proxy untouched. `apply_deterministic_moderator_metrics` writes the new Slovak findings and names the mode in its method note. `src/eval.py` gets an offline `interruptions` command for acceptance.

**Tech Stack:** Python 3, pydantic, click, pytest. No LLM.

**Spec:** `docs/superpowers/specs/2026-12-04-overlap-interruptions-design.md`

**Deviation from spec header:** the spec lists `speaker_runs` (quote-grounding spec) as a module. It is not landed yet and the region logic does not need it: a region is just a maximal run of `Line.crosstalk` lines. This plan does not depend on it.

## Global Constraints

- No LLM calls anywhere in this work.
- No new discipline and no weight change. `interruptions_caused` and `floor_takeovers` stay out of the score.
- `INTERRUPT_MIN_WORDS = 3` (entrants with fewer words in a region are backchannel).
- Only lines at or after `debate_start` are used.
- Transcripts without crosstalk markers: punctuation proxy and its 50% gate unchanged, `floor_takeovers` stays 0, findings text unchanged.
- Finding texts, verbatim:
  - `Vstupy do cudzej reči (z prekrývajúcej sa reči, bez krátkych prikývnutí): <speaker>: <n> (prevzal slovo <m>), ...` ordered by n descending.
  - `Moderátor vstúpil do reči hostí: <guest>: <n>, ...` only when the moderator has at least one entry.
- Nothing is written when counts are zero, in both modes.
- Run tests with `.venv/bin/python -m pytest`.
- The repo has many unrelated untracked files: `git add` only the files named in each task.

## File Structure

| File | Change |
| --- | --- |
| `src/scoring.py` | `INTERRUPT_MIN_WORDS`, `OverlapEntry`, `overlap_entries`, `debate_lines`, `_is_moderator`; mode switch in `transcript_speaker_stats`; `floor_takeovers` on `SpeakerStats` and `SpeakerScore`; new findings and mode note in `apply_deterministic_moderator_metrics` |
| `src/eval.py` | `interruption_summary` + `interruptions` CLI command |
| `tests/test_scoring.py` | Region, mode, scoreboard and audit-text tests |
| `tests/test_eval.py` | `interruption_summary` tests |

---

### Task 1: Overlap regions (`overlap_entries`, `debate_lines`)

**Files:**
- Modify: `src/scoring.py` (imports at top; new code in the "Transcript statistics" section, before `transcript_speaker_stats`)
- Test: `tests/test_scoring.py`

**Interfaces:**
- Consumes: `Line` (`speaker`, `ts`, `crosstalk`, `words`, `seconds`), `parse_lines`, `ts_seconds` from `src/transcript_lines.py`; `_speaker_key(name) -> str` already in `src/scoring.py`.
- Produces:
  - `INTERRUPT_MIN_WORDS: int = 3`
  - `@dataclass OverlapEntry(entrant: str, holder: str, words: int, took_floor: bool, ts: str)` — `entrant`/`holder` are line labels as written; `ts` is the entrant's first crosstalk line in the region.
  - `overlap_entries(lines: list[Line]) -> list[OverlapEntry]` — entries in transcript order, per region in order of the entrant's first line.
  - `debate_lines(transcript: str, debate_start: str | None) -> list[Line]` — parsed lines at or after `debate_start`.

- [ ] **Step 1: Capture the punctuation-mode baseline (before any code change)**

Needed for the Task 4 "identical to today" check on episodes without markers.

```bash
.venv/bin/python - <<'EOF' > /tmp/interruptions_before.json
import json
from pathlib import Path
from src.agents import AnalysisReport
from src.report_models import SpeakerMap
from src.scoring import apply_deterministic_moderator_metrics, transcript_speaker_stats

out = {}
for ep in ["617000", "kY3l9NRgLg4"]:
    payload = json.loads(Path(f"data/reports/{ep}.json").read_text(encoding="utf-8"))
    report = AnalysisReport()
    report.speaker_map = SpeakerMap.model_validate(payload["speaker_map"])
    transcript = Path(f"data/transcripts/{ep}.corrected.txt").read_text(encoding="utf-8")
    apply_deterministic_moderator_metrics(report, transcript)
    stats = transcript_speaker_stats(transcript, report.speaker_map.debate_start)
    out[ep] = {
        "stats": {k: v.model_dump(exclude={"floor_takeovers"}) for k, v in stats.items()},
        "findings": report.moderator_audit.findings,
    }
print(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True))
EOF
```

Expected: `/tmp/interruptions_before.json` exists, contains both episodes, and `617000` shows `"interruptions_caused": 42` for `Matúš Šutaj Eštok`.

- [ ] **Step 2: Write the failing tests**

Add to the `from src.scoring import (...)` block in `tests/test_scoring.py`: `OverlapEntry`, `debate_lines`, `overlap_entries`. Add `from src.transcript_lines import parse_lines`. Append:

```python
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
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_scoring.py -q`
Expected: collection error, `ImportError: cannot import name 'OverlapEntry' from 'src.scoring'`.

- [ ] **Step 4: Implement**

In `src/scoring.py` imports, add `from dataclasses import dataclass` after `import re`, and change the transcript_lines import to:

```python
from src.transcript_lines import Line, parse_lines, strip_markers, ts_seconds
```

Add next to `_INTERJECTION_WORDS = 5`:

```python
# Fewer words than this inside a crosstalk region is backchannel ("áno", "hm").
INTERRUPT_MIN_WORDS = 3
```

Insert right after `_close_turn` and before `transcript_speaker_stats`:

```python
@dataclass
class OverlapEntry:
    entrant: str
    holder: str
    words: int  # entrant's words inside the region
    took_floor: bool  # entrant has the next clean line after the region
    ts: str


def debate_lines(transcript: str, debate_start: str | None) -> list[Line]:
    """Parsed transcript lines at or after `debate_start` (opening recap dropped)."""
    lines = parse_lines(transcript)
    if debate_start:
        start = ts_seconds(debate_start)
        lines = [ln for ln in lines if ln.seconds >= start]
    return lines


def overlap_entries(lines: list[Line]) -> list[OverlapEntry]:
    """Cut-ins read from crosstalk regions (maximal runs of crosstalk lines).

    The holder speaks the clean line before the region; a region with no clean
    line before it is skipped. Every other speaker with at least
    INTERRUPT_MIN_WORDS words in the region is an entrant.
    """
    out: list[OverlapEntry] = []
    i = 0
    while i < len(lines):
        if not lines[i].crosstalk:
            i += 1
            continue
        j = i
        while j < len(lines) and lines[j].crosstalk:
            j += 1
        if i > 0:
            holder = lines[i - 1].speaker
            holder_key = _speaker_key(holder)
            next_key = _speaker_key(lines[j].speaker) if j < len(lines) else None
            entrants: dict[str, OverlapEntry] = {}
            for ln in lines[i:j]:
                key = _speaker_key(ln.speaker)
                if key == holder_key:
                    continue
                entry = entrants.setdefault(
                    key,
                    OverlapEntry(
                        entrant=ln.speaker,
                        holder=holder,
                        words=0,
                        took_floor=key == next_key,
                        ts=ln.ts,
                    ),
                )
                entry.words += ln.words
            out.extend(e for e in entrants.values() if e.words >= INTERRUPT_MIN_WORDS)
        i = j
    return out
```

In `transcript_speaker_stats`, replace the four filtering lines

```python
    lines = parse_lines(transcript)
    if debate_start:
        start = ts_seconds(debate_start)
        lines = [ln for ln in lines if ln.seconds >= start]
```

with

```python
    lines = debate_lines(transcript, debate_start)
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_scoring.py -q`
Expected: all pass (34 existing + 6 new = 40).

- [ ] **Step 6: Commit**

```bash
git add src/scoring.py tests/test_scoring.py
git commit -m "feat: read cut-ins from crosstalk regions"
```

---

### Task 2: Mode switch in `transcript_speaker_stats` and `floor_takeovers`

**Files:**
- Modify: `src/scoring.py` (`SpeakerScore`, `SpeakerStats`, `transcript_speaker_stats`, `score_report` raw-metrics loop)
- Test: `tests/test_scoring.py`

**Interfaces:**
- Consumes: `overlap_entries`, `debate_lines`, `OverlapEntry` from Task 1.
- Produces: `SpeakerStats.floor_takeovers: int = 0`, `SpeakerScore.floor_takeovers: int = 0`. In overlap mode `interruptions_caused` = number of the speaker's entries, `floor_takeovers` = those with `took_floor`.

- [ ] **Step 1: Write the failing tests**

In `test_transcript_speaker_stats_words_and_interruptions`, add one assertion at the end:

```python
    assert stats["b"].floor_takeovers == 0
```

Append:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_scoring.py -q`
Expected: FAIL — `AttributeError: 'SpeakerStats' object has no attribute 'floor_takeovers'` (and `test_overlap_mode_replaces_punctuation_proxy` fails with `assert 1 == 0`).

- [ ] **Step 3: Implement**

In `SpeakerScore`, after `interruptions_caused: int = 0`:

```python
    floor_takeovers: int = 0
```

In `SpeakerStats`, after `interruptions_caused: int = 0`:

```python
    floor_takeovers: int = 0
```

Replace the `transcript_speaker_stats` docstring and the lines from `if not lines:` through `punct_reliable = ...` with:

```python
    """Word/turn counts + interruptions per speaker key, from the transcript.

    Lines before `debate_start` (the opening recap) are ignored. Cross-talk
    markers are not counted as words.

    Overlap mode (any line has a cross-talk marker): interruptions are the
    speaker's `overlap_entries`; floor takeovers are those where the speaker
    has the next clean line.

    Punctuation mode (no markers): speaker B starts a turn while A's previous
    line did not end with terminal punctuation (cut-off mid-sentence). Only
    counted when the transcript is reliably punctuated (most lines end with
    punctuation), otherwise ASR noise would inflate it.
    """
    lines = debate_lines(transcript, debate_start)
    if not lines:
        return {}
    overlap = any(ln.crosstalk for ln in lines)
    texts = [strip_markers(ln.text) for ln in lines]
    punctuated = sum(1 for t in texts if t.endswith(_TERMINAL_PUNCT))
    punct_reliable = not overlap and punctuated / len(lines) >= 0.5
```

Replace the tail of the function

```python
    _close_turn(turn_row, turn_words)
    return stats
```

with

```python
    _close_turn(turn_row, turn_words)
    if overlap:
        for entry in overlap_entries(lines):
            row = stats[_speaker_key(entry.entrant)]
            row.interruptions_caused += 1
            row.floor_takeovers += int(entry.took_floor)
    return stats
```

In `score_report`, after `row.interruptions_caused += st.interruptions_caused`:

```python
        row.floor_takeovers += st.floor_takeovers
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_scoring.py -q`
Expected: all pass (44).

- [ ] **Step 5: Commit**

```bash
git add src/scoring.py tests/test_scoring.py
git commit -m "feat: count interruptions from overlap lines when present"
```

---

### Task 3: Moderator audit findings and mode note

**Files:**
- Modify: `src/scoring.py` (`apply_deterministic_moderator_metrics`, new `_MODERATOR` regex and `_is_moderator` helper near `map_non_contestants`)
- Test: `tests/test_scoring.py`

**Interfaces:**
- Consumes: `debate_lines`, `overlap_entries`, `transcript_speaker_stats`, `SpeakerStats.floor_takeovers`; `SpeakerMap`, `SpeakerRole`, `canonical_speaker` (already imported in `src/scoring.py`).
- Produces: `_is_moderator(name: str, smap: SpeakerMap | None) -> bool`. `apply_deterministic_moderator_metrics` returns two notes: the existing time-share note, then a mode note starting with `"Interruptions (overlap mode)"` or `"Interruptions (punctuation mode)"`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_scoring.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_scoring.py -q -k audit`
Expected: FAIL — `test_audit_overlap_findings` asserts the `Vstupy...` sentence is missing; `test_audit_punctuation_mode_unchanged` fails on `notes[-1]`.

- [ ] **Step 3: Implement**

Below `_NON_CONTESTANT`, add:

```python
_MODERATOR = re.compile(r"\bmoder[aá]tor\b", re.IGNORECASE)
```

After `map_non_contestants`, add:

```python
def _is_moderator(name: str, smap: SpeakerMap | None) -> bool:
    if _MODERATOR.search(name or ""):
        return True
    names = [
        e.name for e in (smap.entries if smap else []) if e.role == SpeakerRole.MODERATOR and e.name
    ]
    return bool(names) and canonical_speaker(name, names) is not None
```

In `apply_deterministic_moderator_metrics`, replace

```python
    start = report.speaker_map.debate_start if report.speaker_map else None
    stats = transcript_speaker_stats(transcript, start)
```

with

```python
    smap = report.speaker_map
    start = smap.debate_start if smap else None
    stats = transcript_speaker_stats(transcript, start)
    lines = debate_lines(transcript, start)
    overlap = any(ln.crosstalk for ln in lines)
```

Replace the whole `interruptions = [...]` block and its `if interruptions:` append with:

```python
    ranked = sorted(stats.values(), key=lambda r: -r.interruptions_caused)
    if overlap:
        entries = [
            f"{s.speaker}: {s.interruptions_caused} (prevzal slovo {s.floor_takeovers})"
            for s in ranked
            if s.interruptions_caused > 0
        ]
        if entries:
            report.moderator_audit.findings.append(
                "Vstupy do cudzej reči (z prekrývajúcej sa reči, bez krátkych "
                "prikývnutí): " + ", ".join(entries)
            )
        by_guest: dict[str, int] = {}
        for e in overlap_entries(lines):
            if _is_moderator(e.entrant, smap) and not _is_moderator(e.holder, smap):
                guest = stats[_speaker_key(e.holder)].speaker
                by_guest[guest] = by_guest.get(guest, 0) + 1
        if by_guest:
            report.moderator_audit.findings.append(
                "Moderátor vstúpil do reči hostí: "
                + ", ".join(
                    f"{g}: {n}" for g, n in sorted(by_guest.items(), key=lambda kv: -kv[1])
                )
            )
    else:
        interruptions = [
            f"{s.speaker}: {s.interruptions_caused}"
            for s in ranked
            if s.interruptions_caused > 0
        ]
        if interruptions:
            report.moderator_audit.findings.append(
                "Prerušenia (deterministický proxy — vstup do reči pred dokončením "
                "vety): " + ", ".join(interruptions)
            )
```

Replace the final `return [...]` with:

```python
    mode_note = (
        "Interruptions (overlap mode): entries into another speaker's floor read "
        f"from cross-talk regions, at least {INTERRUPT_MIN_WORDS} words "
        "(backchannel excluded); a floor takeover is an entry followed by the "
        "entrant's clean line."
        if overlap
        else "Interruptions (punctuation mode): a new turn after a line without "
        "terminal punctuation, counted only when most lines are punctuated."
    )
    return [
        "Moderator time shares and turns computed deterministically from "
        "transcript word counts after the opening recap (LLM estimate replaced).",
        mode_note,
    ]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_scoring.py -q`
Expected: all pass (49).

- [ ] **Step 5: Run the full offline suite**

Run: `.venv/bin/python -m pytest -q`
Expected: all pass (485 before this plan + 15 new in `tests/test_scoring.py` = 500).

- [ ] **Step 6: Commit**

```bash
git add src/scoring.py tests/test_scoring.py
git commit -m "feat: moderator audit reports overlap cut-ins per guest"
```

---

### Task 4: `interruptions` eval command and acceptance

**Files:**
- Modify: `src/eval.py` (new function before `@click.group()`, new command before `if __name__ == "__main__":`)
- Test: `tests/test_eval.py`

**Interfaces:**
- Consumes: `debate_lines`, `overlap_entries`, `transcript_speaker_stats`, `OverlapEntry` from `src/scoring.py`.
- Produces: `interruption_summary(transcript: str, debate_start: str | None) -> dict` with keys:
  - `mode`: `"overlap"` or `"punctuation"`
  - `speakers`: `{label: {"interruptions": int, "floor_takeovers": int}}`, ordered by interruptions descending
  - `by_holder`: `{entrant: {holder: int}}` (empty in punctuation mode)
  - `entries`: list of `OverlapEntry` as dicts (empty in punctuation mode)

- [ ] **Step 1: Write the failing tests**

Add `interruption_summary` to the `from src.eval import ...` line in `tests/test_eval.py`. Append:

```python
def test_interruption_summary_overlap() -> None:
    transcript = (
        "Hosť [00:00]: Rozpočet je v poriadku a deficit klesá.\n"
        "Moderátor [00:05]: (cez seba) Ale to nie je pravda.\n"
        "Moderátor [00:07]: Pýtam sa vás na dlh.\n"
    )
    s = interruption_summary(transcript, None)
    assert s["mode"] == "overlap"
    assert s["speakers"]["Moderátor"] == {"interruptions": 1, "floor_takeovers": 1}
    assert s["by_holder"] == {"Moderátor": {"Hosť": 1}}
    assert s["entries"][0]["words"] == 5


def test_interruption_summary_punctuation() -> None:
    transcript = (
        "Moderator [00:00]: Dobrý večer, vitajte v diskusii.\n"
        "A [00:05]: Chcem povedať, že rozpočet\n"
        "B [00:08]: To nie je pravda!\n"
        "A [00:10]: Nechajte ma dohovoriť.\n"
    )
    s = interruption_summary(transcript, None)
    assert s["mode"] == "punctuation"
    assert s["speakers"]["B"] == {"interruptions": 1, "floor_takeovers": 0}
    assert s["by_holder"] == {} and s["entries"] == []
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_eval.py -q`
Expected: `ImportError: cannot import name 'interruption_summary' from 'src.eval'`.

- [ ] **Step 3: Implement `interruption_summary`**

Add `import random` and `from dataclasses import asdict` to the `src/eval.py` imports. Insert before `@click.group()`:

```python
def interruption_summary(transcript: str, debate_start: str | None) -> dict:
    """Interruption counts per speaker and per holder, as the report would publish them."""
    from src.scoring import debate_lines, overlap_entries, transcript_speaker_stats

    lines = debate_lines(transcript, debate_start)
    overlap = any(ln.crosstalk for ln in lines)
    stats = transcript_speaker_stats(transcript, debate_start)
    entries = overlap_entries(lines) if overlap else []
    by_holder: dict[str, dict[str, int]] = {}
    for e in entries:
        row = by_holder.setdefault(e.entrant, {})
        row[e.holder] = row.get(e.holder, 0) + 1
    return {
        "mode": "overlap" if overlap else "punctuation",
        "speakers": {
            s.speaker: {"interruptions": s.interruptions_caused, "floor_takeovers": s.floor_takeovers}
            for s in sorted(stats.values(), key=lambda r: -r.interruptions_caused)
        },
        "by_holder": by_holder,
        "entries": [asdict(e) for e in entries],
    }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_eval.py -q`
Expected: all pass.

- [ ] **Step 5: Add the CLI command**

Insert before `if __name__ == "__main__":`:

```python
@cli.command()
@click.option("--only", multiple=True, required=True, help="Episode id(s).")
@click.option("--reports", "reports_dir", type=click.Path(path_type=Path, exists=True), default=Path("data/reports"))
@click.option("--transcripts", "transcripts_dir", type=click.Path(path_type=Path, exists=True), default=Path("data/transcripts"))
@click.option("--sample", default=0, type=int, help="Print N random counted entries with context for review.")
@click.option("--seed", default=0, type=int)
def interruptions(
    only: tuple[str, ...], reports_dir: Path, transcripts_dir: Path, sample: int, seed: int
) -> None:
    """Print interruption entries per speaker and per holder (offline, no LLM)."""
    from src.transcript_lines import parse_lines

    for ep in only:
        rpath = reports_dir / f"{ep}.json"
        payload = json.loads(rpath.read_text(encoding="utf-8")) if rpath.exists() else {}
        start = (payload.get("speaker_map") or {}).get("debate_start")
        transcript = (transcripts_dir / f"{ep}.corrected.txt").read_text(encoding="utf-8")
        s = interruption_summary(transcript, start)

        click.echo(f"{ep} mode={s['mode']} debate_start={start}")
        click.echo(f"  {'speaker':<28}{'entries':>8}{'took_floor':>12}")
        for name, row in s["speakers"].items():
            click.echo(f"  {name:<28}{row['interruptions']:>8}{row['floor_takeovers']:>12}")
        for entrant, holders in s["by_holder"].items():
            parts = ", ".join(f"{h}: {n}" for h, n in sorted(holders.items(), key=lambda kv: -kv[1]))
            click.echo(f"  {entrant} -> {parts}")

        if sample and s["entries"]:
            lines = parse_lines(transcript)
            rng = random.Random(seed)
            picked = rng.sample(s["entries"], min(sample, len(s["entries"])))
            for n, e in enumerate(picked, 1):
                idx = next(
                    k for k, ln in enumerate(lines) if ln.ts == e["ts"] and ln.speaker == e["entrant"]
                )
                click.echo(
                    f"\n  #{n} {e['entrant']} -> {e['holder']} at {e['ts']} "
                    f"({e['words']} words, took_floor={e['took_floor']})"
                )
                for ln in lines[max(0, idx - 2) : idx + 3]:
                    click.echo(f"    {ln.speaker} [{ln.ts}]: {ln.text[:160]}")
        click.echo("")
```

- [ ] **Step 6: Smoke-run the command**

Run: `.venv/bin/python -m src.eval interruptions --only FwAsKj4EtME`
Expected: `FwAsKj4EtME mode=overlap debate_start=03:23`, a speaker table and `-> ` holder rows; no traceback.

- [ ] **Step 7: Acceptance — overlap episodes publish counts at most the prototype**

Run: `.venv/bin/python -m src.eval interruptions --only d9OlQlzRbf4 --only 628197 --only FwAsKj4EtME`

Expected: `mode=overlap` for all three, and each speaker's `entries` at most the prototype figure (backchannel removed):

| Episode | Prototype ceiling |
| --- | --- |
| `d9OlQlzRbf4` | Král 100, Blanár 86, Šimečka 65 |
| `628197` | Gudiak 111, Eštok 57, Šimečka 58 |
| `FwAsKj4EtME` | Baránek 33, Eštok 12, Gröhling 10 |

If any count is above its ceiling, stop and investigate (likely a region-boundary bug) before continuing.

- [ ] **Step 8: Acceptance — episodes without markers are identical to today**

```bash
.venv/bin/python - <<'EOF' > /tmp/interruptions_after.json
import json
from pathlib import Path
from src.agents import AnalysisReport
from src.report_models import SpeakerMap
from src.scoring import apply_deterministic_moderator_metrics, transcript_speaker_stats

out = {}
for ep in ["617000", "kY3l9NRgLg4"]:
    payload = json.loads(Path(f"data/reports/{ep}.json").read_text(encoding="utf-8"))
    report = AnalysisReport()
    report.speaker_map = SpeakerMap.model_validate(payload["speaker_map"])
    transcript = Path(f"data/transcripts/{ep}.corrected.txt").read_text(encoding="utf-8")
    apply_deterministic_moderator_metrics(report, transcript)
    stats = transcript_speaker_stats(transcript, report.speaker_map.debate_start)
    out[ep] = {
        "stats": {k: v.model_dump(exclude={"floor_takeovers"}) for k, v in stats.items()},
        "findings": report.moderator_audit.findings,
    }
print(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True))
EOF
diff /tmp/interruptions_before.json /tmp/interruptions_after.json && echo IDENTICAL
.venv/bin/python -m src.eval interruptions --only 617000 --only kY3l9NRgLg4
```

Expected: `IDENTICAL`, and both episodes print `mode=punctuation` with every `took_floor` 0.

- [ ] **Step 9: Acceptance — human review of 20 entries (person, not agent)**

Run: `.venv/bin/python -m src.eval interruptions --only d9OlQlzRbf4 --sample 20 --seed 1`

A person reads the 20 printed entries and marks each as a real cut-in or backchannel. If more than 3 of 20 are backchannel, raise `INTERRUPT_MIN_WORDS` in `src/scoring.py` by 1, rerun `.venv/bin/python -m pytest tests/test_scoring.py tests/test_eval.py -q`, and repeat this step with the same seed. Record the final value and the backchannel count in the commit message.

- [ ] **Step 10: Commit**

```bash
git add src/eval.py tests/test_eval.py
git commit -m "feat: interruptions eval command for overlap cut-ins"
```

If Step 9 changed `INTERRUPT_MIN_WORDS`, also `git add src/scoring.py` and note the new value and review result in the message.
