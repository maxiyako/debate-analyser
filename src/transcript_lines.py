"""Parse 'Label [MM:SS]: text' transcript lines.

Leaf module: imported by scoring, speakers, correction, questions, and
validation, so it must not import anything from `src`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

LINE_RE = re.compile(
    r"^(?P<speaker>[^\[\]]{1,60}?)\s*\[(?P<ts>(?:\d{1,3}:)?\d{1,2}:\d{2})\]\s*:\s*(?P<text>.*)$"
)
_MARKER_RE = re.compile(r"\((?:hovorenie\s+)?cez\s+seba[^)]*\)", re.IGNORECASE)
_WORD_RE = re.compile(r"\w+", re.UNICODE)


def ts_seconds(ts: str) -> int:
    total = 0
    for part in ts.split(":"):
        total = total * 60 + int(part)
    return total


def strip_markers(text: str) -> str:
    """Drop cross-talk annotations so they are not counted as spoken words."""
    return " ".join(_MARKER_RE.sub(" ", text or "").split())


def spoken_tokens(text: str) -> list[tuple[str, int, int]]:
    """Lowercased words with their character range in `text`; cross-talk markers excluded."""
    marks = [m.span() for m in _MARKER_RE.finditer(text or "")]
    return [
        (m.group().lower(), m.start(), m.end())
        for m in _WORD_RE.finditer(text or "")
        if not any(a <= m.start() < b for a, b in marks)
    ]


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

    @property
    def crosstalk(self) -> bool:
        return bool(_MARKER_RE.search(self.text))

    @property
    def seconds(self) -> int:
        return ts_seconds(self.ts)

    @property
    def words(self) -> int:
        return len(strip_markers(self.text).split())


def parse_lines(transcript: str) -> list[Line]:
    out: list[Line] = []
    for raw in (transcript or "").splitlines():
        m = LINE_RE.match(raw.strip())
        if not m:
            continue
        n = len(out)
        out.append(
            Line(
                no=n,
                speaker=m.group("speaker").strip(),
                ts=m.group("ts"),
                text=m.group("text").strip(),
                raw_no=n,
            )
        )
    return out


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


def format_lines(lines: list[Line]) -> str:
    return "".join(f"{ln.speaker} [{ln.ts}]: {ln.text}\n" for ln in lines)
