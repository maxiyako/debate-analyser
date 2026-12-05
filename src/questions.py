"""Question audit: which moderator asks demanded a concrete answer, and
whether the addressed guest gave one.

Moderator turns and answer windows are built in code. With extraction on, an
LLM lists the asks of each turn; code grounds every span, checks the
addressee, merges repeats and builds the answer windows. Without it, or for a
batch whose call failed, the `?` detector finds the candidates. A second LLM
call judges the answers; code validates every dodge against the answer text.
Doubt resolves to `answered`.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Callable

from pydantic import BaseModel, Field

from src.grounding import MIN_QUOTE_LEN, ground_quote
from src.report_models import QuestionItem, QuestionKind, QuestionOutcome, SpeakerMap
from src.transcript_lines import Line, speaker_runs, strip_markers, ts_seconds

logger = logging.getLogger(__name__)

MIN_QUESTION_WORDS = 4
ANSWER_CHARS = 2000
CUT_GAP_S = 3
CONTEXT_LINES = 2
EARLIER_ASKS = 15
_QUESTION = re.compile(r"[^.!?]*\?")
_VOCATIVE = re.compile(r"\b(?:pán|pani|pane)\s+([^\W\d_]+)", re.IGNORECASE)
_TERMINAL = re.compile(r"[.!?…]$")
_TS_ANY = re.compile(r"\[[\d:]+\]")
_REPEAT_KEY = re.compile(r"(?i)^TURN\s+")


def _questions(text: str) -> list[str]:
    return [
        q.strip()
        for q in _QUESTION.findall(strip_markers(text))
        if len(q.split()) >= MIN_QUESTION_WORDS
    ]


def _addressee(text: str, guests: list[str]) -> str | None:
    """The guest addressed by name ('pán Viskupič'); the last such vocative wins."""
    for m in reversed(list(_VOCATIVE.finditer(text))):
        stem = m.group(1).casefold()[:5]
        if len(stem) < 4:
            continue
        hits = [g for g in guests if any(t.casefold().startswith(stem) for t in g.split())]
        if len(hits) == 1:
            return hits[0]
    return None


def _positions(lines: list[Line]) -> dict[int, int]:
    return {ln.no: k for k, ln in enumerate(lines)}


def _line_label(lines: list[Line], k: int) -> str:
    if k >= len(lines):
        return ""
    ln = lines[k]
    return f"{ln.speaker} [{ln.ts}]: {strip_markers(ln.text)[:200]}"


def _cut_evidence(answer: list[Line], lines: list[Line], pos: dict[int, int], marked: bool) -> bool:
    """The guest's last answer line shows a cut-off: it is cross-talk, or another
    speaker's next line is cross-talk within CUT_GAP_S; in a transcript without
    cross-talk markers, it lacks terminal punctuation."""
    if not answer:
        return False
    last = answer[-1]
    if last.crosstalk:
        return True
    nxt = next((ln for ln in lines[pos[last.no] + 1 :] if ln.speaker != last.speaker), None)
    if nxt is not None and nxt.crosstalk and nxt.seconds - last.seconds <= CUT_GAP_S:
        return True
    return not marked and not _TERMINAL.search(strip_markers(last.text))


def extract_question_candidates(
    lines: list[Line],
    moderator: str,
    guests: list[str],
    start_s: int = 0,
    *,
    within: set[int] | None = None,
) -> list[QuestionItem]:
    """The `?` detector: one candidate per run of consecutive moderator lines
    that contains a real question; the last question of the run is the one
    asked. `within` keeps only candidates whose first question line is in it."""
    pos = _positions(lines)
    marked = any(ln.crosstalk for ln in lines)
    items: list[QuestionItem] = []
    i = 0
    while i < len(lines):
        if lines[i].speaker != moderator:
            i += 1
            continue
        end = i
        while end < len(lines) and lines[end].speaker == moderator:
            end += 1
        turn = lines[i:end]
        i = end
        asked = [ln for ln in turn if _questions(ln.text)]
        if not asked or asked[0].seconds < start_s:
            continue
        if within is not None and asked[0].no not in within:
            continue
        question = _questions(asked[-1].text)[-1]
        addressee = next(
            (a for ln in reversed(turn) if (a := _addressee(ln.text, guests))), None
        )
        if addressee is None:
            for nl in lines[end:]:
                if nl.speaker == moderator and _questions(nl.text):
                    break
                if nl.speaker in guests:
                    addressee = nl.speaker
                    break
        if addressee is None:
            continue
        answer: list[Line] = []
        stop = len(lines)
        for k in range(end, len(lines)):
            nl = lines[k]
            if nl.speaker == moderator and _questions(nl.text):
                stop = k
                break
            if nl.speaker == addressee:
                answer.append(nl)
        text = " ".join(t for a in answer if (t := strip_markers(a.text)))
        items.append(
            QuestionItem(
                id=len(items) + 1,
                timestamp=asked[0].ts,
                addressee=addressee,
                question=question[:600],
                answer_words=len(text.split()),
                answer_text=text,
                cut_evidence=_cut_evidence(answer, lines, pos, marked),
                source="legacy",
                ended_by=_line_label(lines, stop),
            )
        )
    return items


@dataclass
class Turn:
    id: int
    line_nos: list[int]  # moderator lines, in order
    ts: str  # first moderator line
    text: str  # moderator text, markers stripped


def moderator_turns(lines: list[Line], moderator: str) -> list[Turn]:
    """The moderator's floor runs: other speakers' cross-talk does not split a
    turn, their clean line ends it."""
    by_no = {ln.no: ln for ln in lines}
    runs = [r for r in speaker_runs(lines) if r.speaker == moderator]
    return [
        Turn(
            id=k,
            line_nos=list(r.line_nos),
            ts=by_no[r.line_nos[0]].ts,
            text=" ".join(t for no in r.line_nos if (t := strip_markers(by_no[no].text))),
        )
        for k, r in enumerate(runs, 1)
    ]


_EXTRACT_PROMPT = (
    "Below are moderator TURNs from a Slovak TV debate. List every distinct demand "
    "the moderator puts to a guest: questions, and also requests with no question "
    "mark ('povedzte dôvody', 'legitímne sa vás pýtam ...').\n"
    "For each ask give:\n"
    "- turn_id: the TURN number.\n"
    "- span: the moderator's words copied exactly from MODERATOR, without "
    "timestamps; join fragments with ' … '.\n"
    "- addressee: one name from GUESTS, 'all' when the ask goes to every guest, "
    "or 'none'.\n"
    "- kind: challenging (a direct question on substance that requires a "
    "concrete answer: a position (yes/no), a number, responsibility, a deadline, "
    "or a confrontation with a contradiction or a fact), open (a soft open "
    "invitation, 'Ako to vidíte?'), procedural (running the debate: "
    "'Dokončíte?', 'Môžeme ísť ďalej?'), or rhetorical (no answer expected).\n"
    "- demand: one Slovak sentence saying what answer is demanded.\n"
    "- repeat_of: the key of an earlier ask with the same demand to the same "
    "guest, else null. An ask's key is TURN.N, where N is its position (1, 2, ...) "
    "among the asks you list for that turn. EARLIER ASKS lists keys from before "
    "these turns.\n"
    "Rules:\n"
    "- Several questions in one turn about one demand ('Stihne sa to? Bude sa to "
    "dať? Ako to máte premyslené?') are one ask whose span covers all of them.\n"
    "- A question the moderator answers himself in the same turn, or a setup "
    "line followed by his own statement, is rhetorical.\n"
    "- Opening and closing words to the audience are not asks.\n"
    "- Judge kind by what the ask demands. The context after shows who speaks "
    "next; do not use it to judge the answer.\n"
)


class ExtractedAsk(BaseModel):
    """Plain strings, so one invented value drops one ask, not the batch."""

    turn_id: int
    span: str
    addressee: str = "none"
    kind: str = ""
    demand: str = ""
    repeat_of: str | None = None


class AskBatch(BaseModel):
    asks: list[ExtractedAsk] = Field(default_factory=list)


def build_extract_prompt(
    turns: list[Turn], lines: list[Line], guests: list[str], earlier: list[tuple[str, str, str]]
) -> str:
    pos = _positions(lines)
    by_no = {ln.no: ln for ln in lines}

    def context(seg: list[Line]) -> str:
        return "\n".join(f"    {ln.speaker} [{ln.ts}]: {ln.text}" for ln in seg) or "    (none)"

    blocks = []
    for t in turns:
        first, last = pos[t.line_nos[0]], pos[t.line_nos[-1]]
        said = " ".join(
            f"[{by_no[no].ts}] {txt}" for no in t.line_nos if (txt := strip_markers(by_no[no].text))
        )
        blocks.append(
            f"TURN {t.id} [{t.ts}]\n"
            f"  context before:\n{context(lines[max(0, first - CONTEXT_LINES) : first])}\n"
            f"  MODERATOR: {said}\n"
            f"  context after:\n{context(lines[last + 1 : last + 1 + CONTEXT_LINES])}"
        )
    head = f"GUESTS: {'; '.join(guests)}\n"
    if earlier:
        head += "EARLIER ASKS:\n" + "\n".join(f"  {k} to {a}: {d}" for k, a, d in earlier) + "\n"
    return _EXTRACT_PROMPT + "\n" + head + "\n" + "\n\n".join(blocks)


@dataclass
class _Ask:
    key: str
    turn: int  # index into the turn list
    kind: QuestionKind
    span: str  # grounded transcript text
    ts: str  # first grounded line
    addressee: str | None
    demand: str
    repeat_of: str | None
    repeats: list[_Ask] = field(default_factory=list)


def extract_asks(
    turns: list[Turn],
    lines: list[Line],
    moderator: str,
    guests: list[str],
    *,
    llm: Callable[[str], AskBatch],
    batch: int,
) -> tuple[list[_Ask], list[list[Turn]], list[str]]:
    """Asks that ground in their turn and come after the first guest line; the
    batches whose call failed; notes."""
    index = {t.id: k for k, t in enumerate(turns)}
    by_no = {ln.no: ln for ln in lines}
    pos = _positions(lines)
    first_guest = next((k for k, ln in enumerate(lines) if ln.speaker in guests), len(lines))
    asks: list[_Ask] = []
    failed: list[list[Turn]] = []
    notes: list[str] = []
    for b in range(0, len(turns), batch):
        chunk = turns[b : b + batch]
        ids = {t.id for t in chunk}
        earlier = [(a.key, a.addressee or "none", a.demand) for a in asks[-EARLIER_ASKS:]]
        try:
            out = llm(build_extract_prompt(chunk, lines, guests, earlier))
        except Exception as exc:  # noqa: BLE001 - this batch falls back to the `?` detector
            failed.append(chunk)
            notes.append(
                (
                    f"Question extraction: turns {chunk[0].id}-{chunk[-1].id} failed ({exc}); "
                    "`?` detector used"
                )[:300]
            )
            continue
        n_in_turn: dict[int, int] = {}
        for a in out.asks:
            if a.turn_id not in ids:
                notes.append(f"Question extraction: ask for unknown turn {a.turn_id} ignored")
                continue
            n_in_turn[a.turn_id] = n = n_in_turn.get(a.turn_id, 0) + 1
            key = f"{a.turn_id}.{n}"
            turn = turns[index[a.turn_id]]
            kind = _as_enum(QuestionKind, a.kind)
            if kind is None:
                notes.append(f"Question extraction: ask {key} [{turn.ts}] has invalid kind {a.kind!r}; dropped")
                continue
            g = ground_quote(_TS_ANY.sub(" ", a.span), lines, moderator, within=set(turn.line_nos))
            if g is None:
                notes.append(
                    f'Question extraction: ask {key} [{turn.ts}] span not found in the turn; '
                    f'dropped: "{a.span[:120]}"'
                )
                continue
            if pos[g.line_nos[0]] < first_guest:
                notes.append(f"Question extraction: ask {key} [{turn.ts}] before any guest spoke; dropped")
                continue
            addressee = a.addressee if a.addressee in guests else _addressee(turn.text, guests)
            asks.append(
                _Ask(
                    key=key,
                    turn=index[a.turn_id],
                    kind=kind,
                    span=g.text,
                    ts=by_no[g.line_nos[0]].ts,
                    addressee=addressee,
                    demand=a.demand.strip(),
                    repeat_of=_REPEAT_KEY.sub("", (a.repeat_of or "").strip()) or None,
                )
            )
    return asks, failed, notes


def build_items(
    asks: list[_Ask], turns: list[Turn], lines: list[Line], guests: list[str]
) -> tuple[list[QuestionItem], list[str]]:
    """Resolve addressees, merge repeats and cut the answer windows."""
    pos = _positions(lines)
    marked = any(ln.crosstalk for ln in lines)
    notes: list[str] = []

    def first(t: int) -> int:
        return pos[turns[t].line_nos[0]]

    def last(t: int) -> int:
        return pos[turns[t].line_nos[-1]]

    def stop_after(t: int, holders: set[int]) -> int:
        nxt = min((h for h in holders if h > t), default=None)
        return first(nxt) if nxt is not None else len(lines)

    ask_turns = {a.turn for a in asks if a.kind != QuestionKind.PROCEDURAL}
    kept: list[_Ask] = []
    for a in asks:
        if a.addressee is None:
            a.addressee = next(
                (
                    ln.speaker
                    for ln in lines[last(a.turn) + 1 : stop_after(a.turn, ask_turns)]
                    if ln.speaker in guests and not ln.crosstalk
                ),
                None,
            )
        if a.addressee is None:
            notes.append(f"Question extraction: ask {a.key} [{a.ts}] has no addressee; dropped")
            continue
        kept.append(a)

    roots: dict[str, _Ask] = {}
    counted: list[_Ask] = []
    for a in kept:
        target = roots.get(a.repeat_of) if a.repeat_of else None
        if target is not None and target.addressee == a.addressee:
            target.repeats.append(a)
            roots[a.key] = target
            continue
        if a.repeat_of:
            notes.append(
                f"Question extraction: ask {a.key} [{a.ts}] repeat_of {a.repeat_of} rejected; counted as new"
            )
        roots[a.key] = a
        counted.append(a)

    bounds = {a.turn for a in counted if a.kind != QuestionKind.PROCEDURAL}
    items: list[QuestionItem] = []
    for a in counted:
        stop = stop_after(max([a.turn, *(r.turn for r in a.repeats)]), bounds)
        inside = {p for r in a.repeats for p in range(first(r.turn), last(r.turn) + 1)}
        answer = [
            lines[p]
            for p in range(last(a.turn) + 1, stop)
            if p not in inside and lines[p].speaker == a.addressee
        ]
        text = " ".join(t for ln in answer if (t := strip_markers(ln.text)))
        items.append(
            QuestionItem(
                id=len(items) + 1,
                timestamp=a.ts,
                addressee=a.addressee,
                question=a.span[:600],
                answer_words=len(text.split()),
                answer_text=text,
                kind=a.kind,
                demand=a.demand,
                repeats=[f"[{r.ts}] {r.span[:300]}" for r in a.repeats],
                cut_evidence=_cut_evidence(answer, lines, pos, marked),
                source="extract",
                ended_by=_line_label(lines, stop),
            )
        )
    return items, notes


def extract_items(
    lines: list[Line],
    moderator: str,
    guests: list[str],
    *,
    llm: Callable[[str], AskBatch],
    batch: int,
) -> tuple[list[QuestionItem], set[int], list[str]]:
    """Counted asks as items; the line numbers of failed batches (for the
    `?` detector); notes."""
    turns = moderator_turns(lines, moderator)
    asks, failed, notes = extract_asks(turns, lines, moderator, guests, llm=llm, batch=batch)
    items, more = build_items(asks, turns, lines, guests)
    pos = _positions(lines)
    fallback = {
        lines[p].no
        for chunk in failed
        for p in range(pos[chunk[0].line_nos[0]], pos[chunk[-1].line_nos[-1]] + 1)
    }
    return items, fallback, notes + more


_MIN_EVIDENCE_CHARS = 15
_TS_PREFIX = re.compile(r"^\s*\[[\d:]+\]\s*")
_BALANCE_MIN_GAP = 4

_OUTCOME_RULES = (
    "outcome:\n"
    "- answered: the answer addresses the core of the question, even if it is "
    "unpleasant, hedged, or combative.\n"
    "- partial: answers part of it but omits the core (the number, the yes/no, "
    "the responsibility).\n"
    "- dodged: switches topic, counter-attacks, or refuses without a "
    "substantive answer.\n"
    "- interrupted: only when the guest was cut off before reaching the core of "
    "an answer.\n"
    "A short answer can be complete: 'áno', 'nie', or one sentence that gives "
    "the position, number or responsibility demanded is answered. Length is "
    "not evidence of evasion.\n"
    "A tough, uncomfortable, or critical answer is answered, not dodged. Be "
    "symmetric across coalition and opposition.\n"
    "For partial and dodged copy 1-2 verbatim excerpts from ANSWER that show "
    "the evasion into `evidence`. `reason`: one sentence in Slovak.\n"
)

_PROMPT = (
    "Classify each moderator question from a Slovak TV debate and judge the "
    "addressed guest's answer.\n"
    "kind:\n"
    "- challenging: a direct question on substance that requires a concrete "
    "answer: a position (yes/no), a number, responsibility, a deadline, or a "
    "confrontation with a contradiction or a fact.\n"
    "- open: a soft open invitation ('Ako to vidíte?').\n"
    "- procedural: running the debate ('Dokončíte?', 'Môžeme ísť ďalej?').\n"
    "- rhetorical: no answer expected.\n"
    "Judge the outcome only for challenging.\n" + _OUTCOME_RULES
)


_OUTCOME_PROMPT = (
    "Each block is a question a moderator put to a guest in a Slovak TV debate, "
    "with the guest's answer. DEMAND says what answer was demanded; ENDED BY is "
    "the line that closed the answer. Judge the answer.\n" + _OUTCOME_RULES
)


class ClassifiedQuestion(BaseModel):
    """The LLM answer as given: enums are plain strings so one invented value
    ('maybe') cannot void the whole batch and silence the audit for everyone."""

    id: int
    kind: str | None = None
    outcome: str | None = None
    evidence: list[str] = Field(default_factory=list)
    reason: str = ""


class QuestionClassification(BaseModel):
    items: list[ClassifiedQuestion] = Field(default_factory=list)


def _as_enum(enum_cls, value: str | None):
    """The enum member for `value`, or None when it is missing or invented."""
    if value is None or value == "":
        return None
    try:
        return enum_cls(value)
    except ValueError:
        return None


def build_question_prompt(items: list[QuestionItem]) -> str:
    blocks = [
        f"#{it.id} [{it.timestamp}] to {it.addressee}\n"
        f"QUESTION: {it.question}\n"
        f"ANSWER ({it.answer_words} words): {it.answer_text[:ANSWER_CHARS]}"
        for it in items
    ]
    return _PROMPT + "\n\n" + "\n\n".join(blocks)


def build_outcome_prompt(items: list[QuestionItem]) -> str:
    blocks = []
    for it in items:
        repeats = "".join(f"\n  repeated: {r}" for r in it.repeats)
        blocks.append(
            f"#{it.id} [{it.timestamp}] to {it.addressee}\n"
            f"DEMAND: {it.demand or '-'}\n"
            f"QUESTION: {it.question}{repeats}\n"
            f"ANSWER ({it.answer_words} words): {it.answer_text[:ANSWER_CHARS]}\n"
            f"ENDED BY: {it.ended_by or 'end of transcript'}"
        )
    return _OUTCOME_PROMPT + "\n\n" + "\n\n".join(blocks)


def _grounded_evidence(evidence: list[str], answer_text: str) -> list[str]:
    """Quotes found in the answer. The length floor drops to the answer's own
    length, so a whole short evasion is its own evidence."""
    from src.validation import normalize, quote_grounded

    answer = normalize(answer_text)
    floor = min(_MIN_EVIDENCE_CHARS, len(answer))
    out = []
    for ev in evidence:
        q = _TS_PREFIX.sub("", ev)
        qn = normalize(q)
        if not qn or len(qn) < floor:
            continue
        # quote_grounded passes anything under MIN_QUOTE_LEN unchecked.
        found = f" {qn} " in f" {answer} " if len(qn) < MIN_QUOTE_LEN else quote_grounded(q, answer_text)
        if found:
            out.append(q)
    return out


def _settle(it: QuestionItem, c: ClassifiedQuestion, notes: list[str]) -> None:
    """The outcome of a challenging item from the LLM's answer and the code rules."""
    it.reason = c.reason
    if it.answer_words == 0:
        it.outcome = QuestionOutcome.INTERRUPTED
        return
    outcome = _as_enum(QuestionOutcome, c.outcome) or QuestionOutcome.ANSWERED
    if outcome == QuestionOutcome.INTERRUPTED and not it.cut_evidence:
        notes.append(
            f"Question audit: #{it.id} [{it.timestamp}] interrupted without cut evidence -> answered"
        )
        outcome = QuestionOutcome.ANSWERED
    if outcome in (QuestionOutcome.PARTIAL, QuestionOutcome.DODGED):
        grounded = _grounded_evidence(c.evidence, it.answer_text)
        if not grounded:
            notes.append(
                f"Question audit: #{it.id} [{it.timestamp}] {outcome.value} without a "
                "grounded answer quote -> answered"
            )
            outcome = QuestionOutcome.ANSWERED
        else:
            it.evidence = [
                f"[{it.timestamp}] otázka: {it.question[:200]}",
                *(f"odpoveď: {q[:200]}" for q in grounded[:2]),
            ]
    it.outcome = outcome


def _answers(
    prompt: str, llm: Callable[[str], QuestionClassification]
) -> tuple[dict[int, ClassifiedQuestion], set[int]]:
    by_id: dict[int, ClassifiedQuestion] = {}
    duplicates: set[int] = set()
    for c in llm(prompt).items:
        if c.id in by_id:
            duplicates.add(c.id)
        by_id[c.id] = c
    return by_id, duplicates


def _unclassified(it: QuestionItem, notes: list[str], note: str) -> None:
    it.kind, it.outcome, it.reason = QuestionKind.OPEN, None, "neklasifikované"
    notes.append(note)


def classify_questions(
    items: list[QuestionItem], *, llm: Callable[[str], QuestionClassification]
) -> list[str]:
    """`?` detector items: the LLM sets kind and outcome; every dodge must quote the answer."""
    notes: list[str] = []
    if not items:
        return notes
    by_id, duplicates = _answers(build_question_prompt(items), llm)
    for it in items:
        c = by_id.get(it.id)
        if it.id in duplicates:
            # Conflicting classifications are doubt: leave the item uncounted.
            _unclassified(it, notes, f"Question audit: duplicate classification for question {it.id} ignored")
            continue
        if c is None:
            _unclassified(it, notes, f"Question audit: #{it.id} [{it.timestamp}] not classified; not counted")
            continue
        kind = _as_enum(QuestionKind, c.kind)
        if kind is None or (c.outcome and _as_enum(QuestionOutcome, c.outcome) is None):
            _unclassified(
                it,
                notes,
                f"Question audit: #{it.id} [{it.timestamp}] invalid classification "
                f"(kind={c.kind!r}, outcome={c.outcome!r}); not counted",
            )
            continue
        it.kind = kind
        if kind != QuestionKind.CHALLENGING:
            it.outcome, it.reason = None, c.reason
            continue
        _settle(it, c, notes)
    return notes


def classify_outcomes(
    items: list[QuestionItem], *, llm: Callable[[str], QuestionClassification]
) -> list[str]:
    """Extracted items: kind is already set; the LLM judges only the answers to
    challenging asks that got any answer at all."""
    notes: list[str] = []
    asked = []
    for it in items:
        if it.kind != QuestionKind.CHALLENGING:
            it.outcome = None
        elif it.answer_words == 0:
            it.outcome = QuestionOutcome.INTERRUPTED
        else:
            asked.append(it)
    if not asked:
        return notes
    by_id, duplicates = _answers(build_outcome_prompt(asked), llm)
    for it in asked:
        c = by_id.get(it.id)
        if it.id in duplicates:
            _unclassified(it, notes, f"Question audit: duplicate classification for question {it.id} ignored")
            continue
        if c is None:
            _unclassified(it, notes, f"Question audit: #{it.id} [{it.timestamp}] not classified; not counted")
            continue
        if c.outcome and _as_enum(QuestionOutcome, c.outcome) is None:
            _unclassified(
                it, notes, f"Question audit: #{it.id} [{it.timestamp}] invalid outcome {c.outcome!r}; not counted"
            )
            continue
        _settle(it, c, notes)
    return notes


def question_counts(items: list[QuestionItem]) -> dict[str, int]:
    challenging = [i for i in items if i.kind == QuestionKind.CHALLENGING]
    return {
        "received": len(items),
        "challenging": len(challenging),
        "interrupted": sum(1 for i in challenging if i.outcome == QuestionOutcome.INTERRUPTED),
        "dodged": sum(1 for i in challenging if i.outcome == QuestionOutcome.DODGED),
        "partial": sum(1 for i in challenging if i.outcome == QuestionOutcome.PARTIAL),
    }


def render_dodges(items: list[QuestionItem]) -> list[str]:
    return [
        f"[{i.timestamp}] {i.question[:160]} → {i.outcome.value}: {i.reason}"
        for i in items
        if i.outcome in (QuestionOutcome.PARTIAL, QuestionOutcome.DODGED)
    ]


def question_balance_finding(items: list[QuestionItem], guests: list[str]) -> str | None:
    counts = {
        g: sum(1 for i in items if i.addressee == g and i.kind == QuestionKind.CHALLENGING)
        for g in guests
    }
    if len(counts) < 2:
        return None
    hi, lo = max(counts.values()), min(counts.values())
    if hi - lo >= _BALANCE_MIN_GAP and hi >= 2 * max(lo, 1):
        return "Nepomer podstatných otázok moderátora: " + ", ".join(
            f"{g}: {n}" for g, n in counts.items()
        )
    return None


def run_question_audit(
    lines: list[Line],
    smap: SpeakerMap,
    *,
    llm: Callable[[str], QuestionClassification],
    extract_llm: Callable[[str], AskBatch] | None = None,
    extract_batch: int = 25,
) -> tuple[list[QuestionItem], list[str]]:
    moderator, guests = smap.moderator(), smap.guests()
    if not moderator or not guests:
        return [], ["Question audit skipped: no moderator or guests in the speaker map"]
    start_s = ts_seconds(smap.debate_start) if smap.debate_start else 0
    notes: list[str] = []
    extracted: list[QuestionItem] = []
    if extract_llm is None:
        legacy = extract_question_candidates(lines, moderator, guests, start_s)
    else:
        try:
            extracted, fallback, notes = extract_items(
                lines, moderator, guests, llm=extract_llm, batch=extract_batch
            )
            legacy = (
                extract_question_candidates(lines, moderator, guests, start_s, within=fallback)
                if fallback
                else []
            )
        except Exception as exc:  # noqa: BLE001 - the `?` detector takes over
            logger.warning("Question extraction failed: %s", exc)
            notes = [f"Question extraction failed ({exc}); `?` detector used"[:300]]
            extracted, legacy = [], extract_question_candidates(lines, moderator, guests, start_s)
    items = sorted([*extracted, *legacy], key=lambda i: ts_seconds(i.timestamp))
    for k, it in enumerate(items, 1):
        it.id = k
    try:
        notes += classify_questions(legacy, llm=llm)
        notes += classify_outcomes(extracted, llm=llm)
    except Exception as exc:  # noqa: BLE001 - responsiveness becomes "no data"
        logger.warning("Question audit failed: %s", exc)
        return [], [*notes, f"Question audit failed: {exc}"[:300]]
    return items, notes


def default_question_llm(settings) -> Callable[[str], QuestionClassification]:
    from src.llm import generate_json

    return lambda prompt: generate_json(
        prompt, QuestionClassification, settings, label="question_audit"
    )


def default_extract_llm(settings) -> Callable[[str], AskBatch]:
    from src.llm import generate_json

    model = settings.judge_model or settings.gemini_model
    return lambda prompt: generate_json(
        prompt, AskBatch, settings, label="question_extract", model=model, temperature=0.0
    )
