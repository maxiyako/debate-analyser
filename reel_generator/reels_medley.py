"""One reel, the sharp lines of one category, back to back.

Same picture, scoreboard and end card as a single reel. Every report entry in
the category is included. AI or the prompt only chooses which part of that
entry plays. Captions come from Whisper on the clip. The score ticks once per
entry. A short fade and a black gap sit between lines. The end card runs once,
after the last line.

    python -m reel_generator.reels_medley --id 628197 --type incivility --pick ask
    python -m reel_generator.reels_medley --id 628197 --type incivility --pick ai
    python -m reel_generator.reels_medley --id 628197 --type fair_conduct --pick ai
    python -m reel_generator.reels_medley --id 628197 --type best --pick ai
    python -m reel_generator.reels_medley --id 628197 --type facts --verdict Misleading --pick ai
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from reel_generator.config import ReelStyle
from reel_generator.frame import _vertex_env
from reel_generator.generator import PACKAGE_ROOT, generate
from reel_generator.highlight import (
    Highlight,
    build_highlight_path,
    highlight_from_report,
)
from reel_generator.paths import DEFAULT_DATA_DIR, find_report, find_transcript
from reel_generator.scoreboard import ScoreEvent, category_of, scoreboard_applies
from reel_generator.transcript import TranscriptLine, load_transcript, parse_timestamp, speaker_match

logger = logging.getLogger(__name__)

# Tight on purpose. The spoken line stays; the old hook and the per-clip
# end card do not. The last segment still gets the shared end card.
MEDLEY_STYLE = replace(
    ReelStyle(),
    hook_lead_s=0.35,
    claim_tail_s=0.45,
    claim_max_s=6.5,
    body_seconds=4.0,
    question_lead_s=0.35,
    dodge_tail_s=0.45,
    dodge_answer_s=4.0,
    dodge_max_s=6.5,
)

# A dodge medley keeps the last 3s of the question at 1x, then runs the answer
# at 3x. Twelve seconds of answer become four on screen.
_DODGE_SPEED = 3.0
_QUESTION_KEEP_S = 3.0
DODGE_MEDLEY_STYLE = replace(
    MEDLEY_STYLE,
    question_lead_s=0.25,
    dodge_tail_s=0.35,
    dodge_answer_s=9.0,
    dodge_max_s=12.0,
)

_COUNTED = {"incivility", "fair_conduct", "facts", "question_dodging", "question_audit", "best"}
_BEST_LIMIT = 8
# Short enough that two lines stay apart, long enough that the join is not a blink.
_CUT_FADE_S = 0.08
_CUT_GAP_S = 0.16
_MOMENT_RE = re.compile(
    r"\[(?P<ts>(?:\d{1,3}:)?\d{1,2}:\d{2})\]\s*:\s*(?P<quote>.*?)"
    r"(?=\s*\|\s*[^|\n]*\[(?:\d{1,3}:)?\d{1,2}:\d{2}\]\s*:|\Z)",
    re.DOTALL,
)
_STAGE_RE = re.compile(r"^\([^)]{1,40}\)\s*")


def highlights_for_category(
    report: dict,
    discussion_id: str,
    lines: list[TranscriptLine],
    kind: str,
    *,
    verdict: str | None = None,
    outcome: str | None = None,
) -> list[Highlight]:
    """Every countable hit of one scoreboard category, earliest first."""
    if kind not in _COUNTED:
        raise ValueError(
            f"{kind} has no running scoreboard. Use one of: {', '.join(sorted(_COUNTED))}"
        )
    if kind == "best":
        pool: list[Highlight] = []
        for sub, sub_verdict, sub_outcome in (
            ("incivility", None, None),
            ("fair_conduct", None, None),
            ("facts", "False", None),
            ("facts", "Misleading", None),
            ("question_audit", None, "dodged"),
        ):
            pool.extend(
                highlights_for_category(
                    report,
                    discussion_id,
                    lines,
                    sub,
                    verdict=sub_verdict,
                    outcome=sub_outcome,
                )
            )
        return _dedupe_highlights(pool)
    if kind == "facts" and verdict not in {"False", "Misleading"}:
        raise ValueError("facts medley needs --verdict False or Misleading")
    items: list[Highlight] = []
    for path in _paths(report, kind, verdict, outcome):
        try:
            item = highlight_from_report(report, path, discussion_id, lines)
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            logger.warning("Skipping %s: %s", path, exc)
            continue
        if not scoreboard_applies(item):
            continue
        try:
            category_of(item)
        except ValueError:
            continue
        items.append(item)
    items.sort(key=lambda item: (item.timestamp_s, item.index or 0))
    return items


def moments_for_category(
    report: dict,
    discussion_id: str,
    lines: list[TranscriptLine],
    kind: str,
    *,
    verdict: str | None = None,
    outcome: str | None = None,
) -> list[Highlight]:
    """One row per quoted line. A report entry with several `|` quotes splits."""
    moments: list[Highlight] = []
    for item in highlights_for_category(
        report, discussion_id, lines, kind, verdict=verdict, outcome=outcome
    ):
        moments.extend(split_moments(item))
    moments.sort(key=lambda item: (item.timestamp_s, item.source_path))
    return moments


def split_moments(item: Highlight) -> list[Highlight]:
    text = item.detail or item.quote
    found = [match for match in _MOMENT_RE.finditer(text) if match.group("quote").strip()]
    if len(found) >= 2:
        pieces: list[Highlight] = []
        for index, match in enumerate(found):
            quote = _spoken(match.group("quote"))
            if not quote:
                continue
            label = match.group("ts")
            pieces.append(
                replace(
                    item,
                    source_path=f"{item.source_path}#m{index}",
                    timestamp_s=parse_timestamp(label),
                    timestamp_label=label,
                    quote=quote,
                    detail=quote,
                )
            )
        return pieces or [item]
    if len(found) == 1:
        quote = _spoken(found[0].group("quote"))
        if quote and quote != item.quote:
            return [replace(item, quote=quote)]
    return [item]


def _spoken(text: str) -> str:
    return _STAGE_RE.sub("", text.strip()).strip()


def group_key(item: Highlight) -> str:
    path = item.source_path
    mark = path.find("#m")
    return path if mark < 0 else path[:mark]


def parse_picks(answer: str, count: int) -> list[int]:
    text = answer.strip().lower()
    if not text:
        raise ValueError("nič nevybrané")
    if text in {"all", "*", "vsetky", "všetky"}:
        return list(range(count))
    chosen: list[int] = []
    for part in re.split(r"[\s,;]+", text):
        if not part.isdigit():
            raise ValueError(f"nepoznám {part!r}. Čísla, čiarka, alebo all.")
        number = int(part)
        if number < 1 or number > count:
            raise ValueError(f"{number} je mimo 1..{count}")
        index = number - 1
        if index not in chosen:
            chosen.append(index)
    if not chosen:
        raise ValueError("nič nevybrané")
    return chosen


def clip_for_every_entry(
    items: list[Highlight],
    choices: list[tuple[int, str | None]],
) -> list[Highlight]:
    """One clip per report entry. A choice only picks the part, never drops an entry."""
    grouped: dict[str, list[Highlight]] = {}
    order: list[str] = []
    for item in items:
        key = group_key(item)
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(item)
    picked: dict[str, tuple[Highlight, str | None]] = {}
    for index, quote in choices:
        if index < 0 or index >= len(items):
            continue
        key = group_key(items[index])
        if key in picked:
            continue
        picked[key] = (items[index], quote)
    chosen: list[Highlight] = []
    for key in order:
        item, quote = picked.get(key, (grouped[key][0], None))
        chosen.append(_narrow(item, quote))
    return chosen


def _narrow(item: Highlight, quote: str | None) -> Highlight:
    if not quote or len(re.findall(r"\w+", quote, re.UNICODE)) < 3:
        return item
    if _fold(quote) not in _fold(item.quote):
        return item
    text = quote.strip()
    return replace(item, quote=text, detail=text)


def _fold(text: str) -> str:
    return re.sub(r"\s+", " ", text.casefold()).strip()


def menu_text(items: list[Highlight]) -> str:
    counts: dict[str, int] = {}
    for item in items:
        key = group_key(item)
        counts[key] = counts.get(key, 0) + 1
    labels: dict[str, str] = {}
    next_label = 1
    rows: list[str] = []
    for number, item in enumerate(items, start=1):
        key = group_key(item)
        extra = ""
        if counts[key] > 1:
            if key not in labels:
                labels[key] = str(next_label)
                next_label += 1
            extra = f"  (útok {labels[key]})"
        rows.append(f"{number}. [{item.timestamp_label}] {item.speaker}{extra}")
        rows.append(f"   {item.quote}")
    return "\n".join(rows)


def ask_picks(items: list[Highlight], *, input_fn=input, print_fn=print) -> list[Highlight]:
    """Every report entry plays. A multi-quote entry asks which part."""
    print_fn(menu_text(items))
    print_fn("")
    print_fn("Do reels idú všetky. Pri útoku s viacerými citátmi vyber jeden riadok.")
    grouped: dict[str, list[int]] = {}
    order: list[str] = []
    for index, item in enumerate(items):
        key = group_key(item)
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(index)
    choices: list[tuple[int, str | None]] = []
    for key in order:
        indexes = grouped[key]
        if len(indexes) == 1:
            choices.append((indexes[0], None))
            continue
        labels = ", ".join(str(index + 1) for index in indexes)
        while True:
            try:
                answer = input_fn(f"Útok, citáty {labels}. Ktorý? ").strip()
            except EOFError as exc:
                raise ValueError("výber zrušený") from exc
            if answer.isdigit() and int(answer) - 1 in indexes:
                choices.append((int(answer) - 1, None))
                break
            print_fn(f"error: vyber jedno z {labels}")
    return clip_for_every_entry(items, choices)


def ai_picks(items: list[Highlight]) -> list[Highlight]:
    project, location, model = _vertex_env()
    if not project:
        raise RuntimeError("GCP_PROJECT_ID is not set")
    from google import genai
    from google.genai import types

    client = genai.Client(
        vertexai=True,
        project=project,
        location=location or "global",
        http_options=types.HttpOptions(timeout=60_000),
    )
    response = client.models.generate_content(
        model=model or "gemini-2.5-pro",
        contents=_pick_prompt(items),
        config=types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
            response_schema={
                "type": "object",
                "properties": {
                    "parts": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "n": {"type": "integer"},
                                "quote": {"type": "string"},
                            },
                            "required": ["n", "quote"],
                        },
                    }
                },
                "required": ["parts"],
            },
        ),
    )
    payload = getattr(response, "parsed", None)
    if not isinstance(payload, dict):
        payload = json.loads(response.text or "{}")
    return clip_for_every_entry(items, choices_from_model(payload, len(items)))


def choices_from_model(payload: dict, count: int) -> list[tuple[int, str | None]]:
    raw = payload.get("parts")
    if not isinstance(raw, list) or not raw:
        raise ValueError("model nevrátil parts")
    choices: list[tuple[int, str | None]] = []
    for row in raw:
        if not isinstance(row, dict):
            continue
        try:
            number = int(row.get("n"))
        except (TypeError, ValueError):
            continue
        if number < 1 or number > count:
            continue
        quote = str(row.get("quote") or "").strip()
        choices.append((number - 1, quote or None))
    if not choices:
        raise ValueError("model nevrátil žiadnu časť")
    return choices


def _pick_prompt(items: list[Highlight]) -> str:
    lines = []
    for number, item in enumerate(items, start=1):
        lines.append(
            f"{number}. group={group_key(item)} [{item.timestamp_label}] {item.speaker}: {item.quote}"
        )
    return (
        "Each group is one foul. Every group must appear in the reel. Do not drop a group. "
        "For each group choose exactly one line, the sharpest part, and copy the shortest "
        "verbatim span of that line that is the hit itself, not the setup. "
        "Keep the words exactly as written. If the whole line is already the hit, copy the whole line.\n"
        + "\n".join(lines)
        + '\nReply JSON only: {"parts": [{"n": 1, "quote": "the hit"}]}'
    )


def narrow_choices(
    items: list[Highlight],
    choices: list[tuple[int, str | None]],
    limit: int = _BEST_LIMIT,
) -> list[Highlight]:
    """Keep only the chosen lines, in the order the model ranked them, capped."""
    seen: set[int] = set()
    chosen: list[Highlight] = []
    for index, quote in choices:
        if index in seen or index < 0 or index >= len(items):
            continue
        seen.add(index)
        chosen.append(_narrow(items[index], quote))
        if len(chosen) >= limit:
            break
    if not chosen:
        raise ValueError("nič nevybrané")
    return chosen


def best_picks(items: list[Highlight]) -> list[Highlight]:
    """Vertex picks the lines a viewer must not miss. Everything else stays out."""
    project, location, model = _vertex_env()
    if not project:
        raise RuntimeError("GCP_PROJECT_ID is not set")
    from google import genai
    from google.genai import types

    client = genai.Client(
        vertexai=True,
        project=project,
        location=location or "global",
        http_options=types.HttpOptions(timeout=90_000),
    )
    response = client.models.generate_content(
        model=model or "gemini-2.5-pro",
        contents=_best_prompt(items),
        config=types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
            response_schema={
                "type": "object",
                "properties": {
                    "parts": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "n": {"type": "integer"},
                                "quote": {"type": "string"},
                            },
                            "required": ["n", "quote"],
                        },
                    }
                },
                "required": ["parts"],
            },
        ),
    )
    payload = getattr(response, "parsed", None)
    if not isinstance(payload, dict):
        payload = json.loads(response.text or "{}")
    return narrow_choices(items, choices_from_model(payload, len(items)))


def _best_prompt(items: list[Highlight]) -> str:
    lines = []
    for number, item in enumerate(items, start=1):
        lines.append(
            f"{number}. [{item.timestamp_label}] {item.speaker} ({item.kind}/{item.outcome or '—'}): {item.quote}"
        )
    return (
        "Cut one reel: the cream of this debate, only what a viewer must not miss. "
        f"Pick 6 to {_BEST_LIMIT} lines. Rank the essential ones first. "
        "Mix speakers. Prefer one sharp lie, one personal attack, one dodge, and one genuinely "
        "fair line when that line is the moment. Skip repeats of the same exchange and mild lines. "
        "Do not pick every line.\n"
        "For each pick, n is the line number. quote is the shortest verbatim span of that line "
        "that is the hit itself. Keep the words exactly as written.\n"
        + "\n".join(lines)
        + '\nReply JSON only: {"parts": [{"n": 1, "quote": "the hit"}]}'
    )


def ask_subset(items: list[Highlight], *, input_fn=input, print_fn=print) -> list[Highlight]:
    """The caller names the lines that make the reel. Unnamed lines stay out."""
    print_fn(menu_text(items))
    print_fn("")
    print_fn("Čísla riadkov, ktoré idú do výberu (napr. 1,4,7).")
    while True:
        try:
            answer = input_fn("Výber: ").strip()
        except EOFError as exc:
            raise ValueError("výber zrušený") from exc
        try:
            indexes = parse_picks(answer, len(items))
        except ValueError as exc:
            print_fn(f"error: {exc}")
            continue
        return narrow_choices(items, [(index, None) for index in indexes])


def _dedupe_highlights(items: list[Highlight]) -> list[Highlight]:
    """One line per speaker moment. A dodge listed twice does not play twice."""
    kept: list[Highlight] = []
    for item in sorted(items, key=lambda row: (row.timestamp_s, row.source_path)):
        if any(
            speaker_match(item.speaker, seen.speaker) and abs(item.timestamp_s - seen.timestamp_s) < 12
            for seen in kept
        ):
            continue
        kept.append(item)
    return kept


def events_for_medley(items: list[Highlight]) -> list[ScoreEvent]:
    """One tick per shown line. Skipped lines do not move the score."""
    ordered = sorted(items, key=lambda item: (item.timestamp_s, item.source_path))
    events: list[ScoreEvent] = []
    for order, item in enumerate(ordered):
        category, _label, _accent = category_of(item)
        events.append(ScoreEvent(item.speaker, category, item.timestamp_s, order, item.source_path))
    return events


def _paths(report: dict, kind: str, verdict: str | None, outcome: str | None) -> list[str]:
    paths: list[str] = []
    if kind in {"incivility", "fair_conduct"}:
        for block in (report.get("behavioral_analysis") or {}).get("speakers") or []:
            speaker = str(block.get("speaker") or "")
            rows = (block.get("civility") or {}).get(kind) or []
            for index, _text in enumerate(rows):
                paths.append(build_highlight_path(speaker, kind, index))
        return paths
    if kind == "facts":
        seen: dict[tuple[str, str], int] = {}
        for fact in report.get("facts") or []:
            speaker = str(fact.get("speaker") or "")
            found = str(fact.get("verdict") or "")
            if found != verdict:
                continue
            index = seen.get((speaker, found), 0)
            seen[(speaker, found)] = index + 1
            paths.append(build_highlight_path(speaker, "facts", index, verdict=found))
        return paths
    wanted = outcome or "dodged"
    if kind == "question_dodging":
        for block in (report.get("behavioral_analysis") or {}).get("speakers") or []:
            speaker = str(block.get("speaker") or "")
            for index, _text in enumerate(block.get("question_dodging") or []):
                paths.append(build_highlight_path(speaker, "question_dodging", index))
        return paths
    seen_speaker: dict[str, int] = {}
    for audit in report.get("question_audit") or []:
        if str(audit.get("outcome") or "") != wanted:
            continue
        speaker = str(audit.get("addressee") or "")
        index = seen_speaker.get(speaker, 0)
        seen_speaker[speaker] = index + 1
        paths.append(build_highlight_path(speaker, "question_audit", index, outcome=wanted))
    return paths


def render_medley(
    discussion_id: str,
    kind: str,
    *,
    verdict: str | None = None,
    outcome: str | None = None,
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    video: Path | None = None,
    pick: str = "ask",
    choose=None,
) -> Path:
    data_dir = data_dir or DEFAULT_DATA_DIR
    report_path = find_report(data_dir, discussion_id)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    lines = load_transcript(find_transcript(data_dir, discussion_id))
    moments = moments_for_category(
        report, discussion_id, lines, kind, verdict=verdict, outcome=outcome
    )
    if not moments:
        raise ValueError(f"no {kind} hits to cut for {discussion_id}")
    if kind == "best":
        if choose is not None:
            chosen = narrow_choices(moments, [(index, None) for index in choose(moments)])
        elif pick == "ai":
            chosen = best_picks(moments)
        elif pick == "ask":
            chosen = ask_subset(moments)
        else:
            raise ValueError(f"unknown pick mode {pick!r}")
    elif choose is not None:
        chosen = clip_for_every_entry(moments, [(index, None) for index in choose(moments)])
    elif pick == "ai":
        chosen = ai_picks(moments)
    elif pick == "ask":
        chosen = ask_picks(moments)
    else:
        raise ValueError(f"unknown pick mode {pick!r}")
    chosen.sort(key=lambda item: (item.timestamp_s, item.source_path))
    if not chosen:
        raise ValueError("nič nevybrané")
    for item in chosen:
        print(f"[{item.timestamp_label}] {item.speaker}: {item.quote}")
    events = events_for_medley(chosen)
    out_dir = output_dir or (PACKAGE_ROOT / "output" / discussion_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    pieces: list[Path] = []
    for index, item in enumerate(chosen):
        last = index == len(chosen) - 1
        playable = replace(item, index=1000 + index)
        dodge = item.kind in {"question_dodging", "question_audit"} and item.outcome == "dodged"
        result = generate(
            discussion_id,
            item.source_path,
            data_dir=data_dir,
            output_dir=out_dir,
            video=video,
            style=DODGE_MEDLEY_STYLE if dodge else MEDLEY_STYLE,
            align="proportional",
            frame_with_llm=False,
            hear=True,
            end_card=last,
            prepared=playable,
            score_events=events,
            answer_speed=_DODGE_SPEED if dodge else None,
            answer_pitch=dodge,
            question_keep_s=_QUESTION_KEEP_S if dodge else None,
        )
        if not result.rendered:
            raise RuntimeError(f"segment was not rendered: {item.source_path}")
        pieces.append(result.output_path)
        logger.warning(
            "Medley %d/%d %s %.1fs",
            index + 1,
            len(chosen),
            item.speaker,
            item.timestamp_s,
        )
    destination = out_dir / f"{discussion_id}_medley_{_slug(kind, verdict)}.mp4"
    _join(pieces, destination, MEDLEY_STYLE)
    return destination


def _slug(kind: str, verdict: str | None) -> str:
    if verdict:
        return f"{kind}_{verdict.lower()}"
    return kind


def _join(pieces: list[Path], destination: Path, style: ReelStyle) -> None:
    """Fade each join and hold a short black gap so two lines do not run together."""
    if len(pieces) == 1:
        _concat_copy([pieces[0]], destination)
        return
    durations = [_probe_duration(path) for path in pieces]
    filters: list[str] = []
    video_labels: list[str] = []
    audio_labels: list[str] = []
    for index, duration in enumerate(durations):
        fade_in = index > 0
        fade_out = index < len(pieces) - 1
        video = _fade_video(index, duration, fade_in, fade_out, style)
        audio = _fade_audio(index, duration, fade_in, fade_out)
        filters.append(video)
        filters.append(audio)
        video_labels.append(f"[v{index}]")
        audio_labels.append(f"[a{index}]")
        if fade_out:
            filters.append(
                f"color=c=black:s={style.width}x{style.height}:r={style.fps}:d={_CUT_GAP_S:.3f},"
                f"setsar=1,format=yuv420p[g{index}v]"
            )
            filters.append(
                f"anullsrc=r=48000:cl=stereo:d={_CUT_GAP_S:.3f}[g{index}a]"
            )
            video_labels.append(f"[g{index}v]")
            audio_labels.append(f"[g{index}a]")
    pairs = "".join(video + audio for video, audio in zip(video_labels, audio_labels))
    filters.append(f"{pairs}concat=n={len(video_labels)}:v=1:a=1[vout][aout]")
    command = ["ffmpeg", "-y", "-v", "error"]
    for path in pieces:
        command += ["-i", str(path)]
    command += [
        "-filter_complex",
        ";".join(filters),
        "-map",
        "[vout]",
        "-map",
        "[aout]",
        "-c:v",
        "libx264",
        "-preset",
        style.preset,
        "-crf",
        str(style.crf),
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        style.audio_bitrate,
        "-movflags",
        "+faststart",
        str(destination),
    ]
    _run(command, "medley join failed")


def _fade_video(
    index: int,
    duration: float,
    fade_in: bool,
    fade_out: bool,
    style: ReelStyle,
) -> str:
    chain = (
        f"[{index}:v]scale={style.width}:{style.height},setsar=1,format=yuv420p,"
        f"fps={style.fps},setpts=PTS-STARTPTS"
    )
    if fade_in:
        chain += f",fade=t=in:st=0:d={_CUT_FADE_S:.3f}"
    if fade_out:
        start = max(0.0, duration - _CUT_FADE_S)
        chain += f",fade=t=out:st={start:.3f}:d={_CUT_FADE_S:.3f}"
    return f"{chain}[v{index}]"


def _fade_audio(index: int, duration: float, fade_in: bool, fade_out: bool) -> str:
    chain = f"[{index}:a]aresample=48000,aformat=channel_layouts=stereo"
    if fade_in:
        chain += f",afade=t=in:st=0:d={_CUT_FADE_S:.3f}"
    if fade_out:
        start = max(0.0, duration - _CUT_FADE_S)
        chain += f",afade=t=out:st={start:.3f}:d={_CUT_FADE_S:.3f}"
    return f"{chain}[a{index}]"


def _concat_copy(pieces: list[Path], destination: Path) -> None:
    listing = destination.with_suffix(".txt")
    listing.write_text(
        "".join(f"file '{path.resolve()}'\n" for path in pieces),
        encoding="utf-8",
    )
    _run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(listing),
            "-c",
            "copy",
            str(destination),
        ],
        "medley concat failed",
    )


def _probe_duration(path: Path) -> float:
    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=nw=1:nk=1",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}")
    return float(completed.stdout.strip())


def _run(command: list[str], label: str) -> None:
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        tail = (completed.stderr or "").strip().splitlines()[-20:]
        raise RuntimeError(label + ":\n" + "\n".join(tail))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cut the sharp lines of one category into one reel.")
    parser.add_argument("--id", required=True)
    parser.add_argument("--type", required=True, choices=sorted(_COUNTED))
    parser.add_argument("--verdict", default=None, help="Facts only: False or Misleading.")
    parser.add_argument("--outcome", default=None, help="Question audits. Default dodged.")
    parser.add_argument(
        "--pick",
        choices=["ask", "ai"],
        default="ask",
        help="How to choose the part inside each entry. Every entry is included.",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        path = render_medley(
            args.id,
            args.type,
            verdict=args.verdict,
            outcome=args.outcome,
            data_dir=args.data_dir,
            output_dir=args.out_dir,
            video=args.video,
            pick=args.pick,
        )
    except (FileNotFoundError, KeyError, IndexError, ValueError, TypeError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"output: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
