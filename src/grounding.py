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
from typing import TYPE_CHECKING, Callable

from pydantic import BaseModel, Field

from src.correction import number_tokens
from src.transcript_lines import Line, Run, format_lines, speaker_runs, spoken_tokens, strip_markers

if TYPE_CHECKING:
    from config import Settings
    from src.agents import ExtractedClaim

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
