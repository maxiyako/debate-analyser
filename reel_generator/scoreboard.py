"""Match-style HUD. One discipline, the scored guests, score ticks when the stamp hits.

Two guests stay left and right. Three or four guests share one bar, still
without the moderator, who is not scored on these metrics. The number on
screen is how many events of this category that speaker already has at this
moment. The caught action adds one, in time with the blinking stamp.
"""

from __future__ import annotations

import logging
import subprocess
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from reel_generator.config import ReelStyle, find_font_file
from reel_generator.highlight import (
    Highlight,
    build_highlight_path,
    highlight_from_report,
)
from reel_generator.transcript import TranscriptLine, speaker_match

logger = logging.getLogger(__name__)

# key, on-screen label, chip colour
_CATEGORIES: dict[tuple[str, str], tuple[str, str, str]] = {
    ("fact", "False"): ("loz", "LOŽ", "#FF0000"),
    ("fact", "Misleading"): ("misleading", "ZAVÁDZAJÚCE", "#FF6A00"),
    ("incivility", ""): ("incivility", "ÚTOK", "#FF0000"),
    ("fair_conduct", ""): ("fair", "FÉR", "#1F7A3A"),
    ("question_dodging", "dodged"): ("dodge", "NEODPOVEDANIE", "#FF0000"),
    ("question_audit", "dodged"): ("dodge", "NEODPOVEDANIE", "#FF0000"),
}

_STRIP_FOUR = 168

_STRIP_H = 96
_BAR_TOP = 8
_BAR_BOTTOM = 84
_FLASH_YELLOW = (255, 230, 0, 255)
_END_CARD_S = 3.0
_BANNER_BLINK_S = 1.0
_END_CARD_SIZE = 96
_END_CARD_LINES = (
    ("Chcete vedieť ako dopadol tento zápas?", (255, 255, 255, 255)),
    ("Sledujte stránku Politický VAR", _FLASH_YELLOW),
)
_FOOTER = "Finálne skóre zápasu je na stránke Politický VAR..."


@dataclass(frozen=True)
class ScoreEvent:
    speaker: str
    category: str
    timestamp_s: float
    order: int
    source_path: str


@dataclass(frozen=True)
class ScoreSlot:
    name: str
    speaker: str
    before: int
    after: int


@dataclass(frozen=True)
class ScoreBoard:
    left_name: str
    right_name: str
    left_speaker: str
    right_speaker: str
    label: str
    accent: str
    left_before: int
    left_after: int
    right_before: int
    right_after: int
    scoring_side: str  # "left" or "right" when the hit is one of the first two
    slots: tuple[ScoreSlot, ...] = ()
    scoring_index: int = 0


@dataclass(frozen=True)
class HudFrames:
    before: Path
    after: Path
    flash: Path


def scoreboard_applies(highlight: Highlight) -> bool:
    """True when the match panel, not the blinking stamp, marks this highlight."""
    try:
        category_of(highlight)
    except ValueError:
        return False
    return True


def category_of(highlight: Highlight) -> tuple[str, str, str]:
    key = (highlight.kind, highlight.outcome if highlight.kind == "fact" or highlight.outcome == "dodged" else "")
    if highlight.kind in {"incivility", "fair_conduct"}:
        key = (highlight.kind, "")
    found = _CATEGORIES.get(key)
    if found is None:
        raise ValueError(
            f"no scoreboard category for {highlight.kind}/{highlight.outcome or '—'}"
        )
    return found


def collect_score_events(
    report: dict,
    lines: list[TranscriptLine],
    discussion_id: str,
) -> list[ScoreEvent]:
    """Every countable foul, in report order, with a debate timestamp."""
    events: list[ScoreEvent] = []
    order = 0
    facts = report.get("facts") or []
    seen: dict[tuple[str, str], int] = {}
    for fact in facts:
        speaker = str(fact.get("speaker") or "")
        verdict = str(fact.get("verdict") or "")
        if verdict not in {"False", "Misleading"}:
            continue
        index = seen.get((speaker, verdict), 0)
        seen[(speaker, verdict)] = index + 1
        path = build_highlight_path(speaker, "facts", index, verdict=verdict)
        item = _place(report, path, discussion_id, lines)
        if item is None:
            continue
        cat, _label, _accent = category_of(item)
        events.append(
            ScoreEvent(item.speaker, cat, item.timestamp_s, order, item.source_path)
        )
        order += 1

    for block in (report.get("behavioral_analysis") or {}).get("speakers") or []:
        speaker = str(block.get("speaker") or "")
        civility = block.get("civility") or {}
        for index, _text in enumerate(civility.get("incivility") or []):
            path = build_highlight_path(speaker, "incivility", index)
            item = _place(report, path, discussion_id, lines)
            if item is None:
                continue
            events.append(
                ScoreEvent(item.speaker, "incivility", item.timestamp_s, order, item.source_path)
            )
            order += 1
        for index, _text in enumerate(civility.get("fair_conduct") or []):
            path = build_highlight_path(speaker, "fair_conduct", index)
            item = _place(report, path, discussion_id, lines)
            if item is None:
                continue
            events.append(
                ScoreEvent(item.speaker, "fair", item.timestamp_s, order, item.source_path)
            )
            order += 1
        for index, _text in enumerate(block.get("question_dodging") or []):
            path = build_highlight_path(speaker, "question_dodging", index)
            item = _place(report, path, discussion_id, lines)
            if item is None or item.outcome != "dodged":
                continue
            events.append(
                ScoreEvent(item.speaker, "dodge", item.timestamp_s, order, item.source_path)
            )
            order += 1

    seen_dodge: dict[str, int] = {}
    for audit in report.get("question_audit") or []:
        if str(audit.get("outcome") or "") != "dodged":
            continue
        speaker = str(audit.get("addressee") or "")
        index = seen_dodge.get(speaker, 0)
        seen_dodge[speaker] = index + 1
        path = build_highlight_path(speaker, "question_audit", index, outcome="dodged")
        item = _place(report, path, discussion_id, lines)
        if item is None:
            continue
        if any(
            event.category == "dodge"
            and speaker_match(event.speaker, item.speaker)
            and abs(event.timestamp_s - item.timestamp_s) < 15
            for event in events
        ):
            continue
        events.append(
            ScoreEvent(item.speaker, "dodge", item.timestamp_s, order, item.source_path)
        )
        order += 1
    return events


def _place(report: dict, path: str, discussion_id: str, lines: list[TranscriptLine]):
    """One score event, or None when the quote cannot be placed on the transcript."""
    try:
        return highlight_from_report(report, path, discussion_id, lines)
    except ValueError as exc:
        logger.warning("Skipping score event %s: %s", path, exc)
        return None


def board_for_highlight(
    events: list[ScoreEvent],
    highlight: Highlight,
    report: dict,
) -> ScoreBoard:
    category, label, accent = category_of(highlight)
    current = next(
        (event for event in events if event.source_path == highlight.source_path),
        None,
    )
    if current is None:
        current = next(
            (
                event
                for event in events
                if event.category == category
                and speaker_match(event.speaker, highlight.speaker)
                and abs(event.timestamp_s - highlight.timestamp_s) < 15
            ),
            None,
        )
    if current is None:
        raise KeyError(f"highlight {highlight.source_path} is not in the score events")
    speakers = _panel_speakers(report, highlight)
    moment = (current.timestamp_s, current.order)

    def tally(speaker: str) -> int:
        return sum(
            1
            for event in events
            if event.category == category
            and speaker_match(event.speaker, speaker)
            and (event.timestamp_s, event.order) < moment
        )

    scoring_index = next(
        index
        for index, speaker in enumerate(speakers)
        if speaker_match(highlight.speaker, speaker)
    )
    slots = tuple(
        ScoreSlot(
            name=_short_name(speaker),
            speaker=speaker,
            before=tally(speaker),
            after=tally(speaker) + (1 if index == scoring_index else 0),
        )
        for index, speaker in enumerate(speakers)
    )
    left, right = slots[0], slots[1]
    return ScoreBoard(
        left_name=left.name,
        right_name=right.name,
        left_speaker=left.speaker,
        right_speaker=right.speaker,
        label=label,
        accent=accent,
        left_before=left.before,
        left_after=left.after,
        right_before=right.before,
        right_after=right.after,
        scoring_side="left" if scoring_index == 0 else "right",
        slots=slots,
        scoring_index=scoring_index,
    )


def render_hud(board: ScoreBoard, destination_dir: Path, style: ReelStyle | None = None) -> HudFrames:
    style = style or ReelStyle()
    destination_dir.mkdir(parents=True, exist_ok=True)
    font_file = find_font_file()
    before = destination_dir / "hud_before.png"
    after = destination_dir / "hud_after.png"
    flash = destination_dir / "hud_flash.png"
    _paint(before, board, "before", style.width, font_file, flash=False)
    _paint(after, board, "after", style.width, font_file, flash=False)
    _paint(flash, board, "after", style.width, font_file, flash=True)
    return HudFrames(before, after, flash)


def _retimed_video(stamp_start: float, answer_speed: float | None) -> str:
    """Question stays at 1x. From the stamp on, the dodge answer can run faster."""
    if not answer_speed:
        return "[0:v]setpts=PTS[src];"
    start = f"{stamp_start:.3f}"
    return (
        f"[0:v]split[vhead][vtail];"
        f"[vhead]trim=end={start},setpts=PTS-STARTPTS,fps=30[head];"
        f"[vtail]trim=start={start},setpts=(PTS-STARTPTS)/{answer_speed:.3f},fps=30[tail];"
        f"[head][tail]concat=n=2:v=1:a=0[src];"
    )


def pitch_follows_speed(answer_speed: float | None, answer_pitch: bool) -> bool:
    """A sped-up dodge answer rises in pitch. Slow playback keeps the requested tone."""
    if answer_speed is not None and answer_speed > 1:
        return True
    return answer_pitch


def _retimed_audio(
    stamp_start: float,
    answer_speed: float | None,
    _duration_s: float,
    pad_s: float = _END_CARD_S,
    pitch: bool = False,
) -> str:
    pad = f",apad=pad_dur={pad_s:.3f}" if pad_s else ""
    if not answer_speed:
        return f"[0:a]anull{pad}[aout]" if pad else "[0:a]anull[aout]"
    start = f"{stamp_start:.3f}"
    if pitch:
        # asetrate plays the same samples faster, so the pitch rises with the speed.
        rate = 48000
        head = f",aresample={rate}[ah]"
        tail = (
            f",aresample={rate},asetrate={int(rate * answer_speed)},aresample={rate}[at]"
        )
    else:
        head = "[ah]"
        tail = f",atempo={answer_speed:.3f}[at]"
    return (
        f"[0:a]asplit[ahead][atail];"
        f"[ahead]atrim=end={start},asetpts=PTS-STARTPTS{head};"
        f"[atail]atrim=start={start},asetpts=PTS-STARTPTS{tail};"
        f"[ah][at]concat=n=2:v=0:a=1{pad}[aout]"
    )


def burn_hud(
    video: Path,
    destination: Path,
    frames: HudFrames,
    *,
    stamp_start: float,
    stamp_end: float,
    style: ReelStyle | None = None,
    answer_speed: float | None = None,
    end_card: bool = True,
    answer_pitch: bool = False,
) -> None:
    """Overlay the HUD on a finished reel. Score swaps when the flagged line starts.

    The bar blinks yellow for one second from that moment, then holds the new
    score. The last 3 seconds are a blurred end card, unless `end_card` is
    false (a medley segment).     The footer stays either way. `answer_speed` plays a dodge answer (from the
    flag on) faster and raises the pitch with it, the way a faster tape does.
    """
    style = style or ReelStyle()
    duration = _duration(video)
    if answer_speed is not None and answer_speed > 1:
        content = stamp_start + max(0.0, duration - stamp_start) / answer_speed
        answer_pitch = pitch_follows_speed(answer_speed, answer_pitch)
    else:
        content = duration
        answer_speed = None
    pad = _END_CARD_S if end_card else 0.0
    total = content + pad
    # Banner only. One second, twice the old stamp rate, then locked.
    period = (style.blink_on_s + style.blink_off_s) / 2
    on = style.blink_on_s / 2
    start = f"{stamp_start:.3f}"
    blink_end = stamp_start + _BANNER_BLINK_S
    end = f"{blink_end:.3f}"
    cut = f"{content:.3f}"
    phase = f"lt(mod(t-{start}\\,{period:.3f})\\,{on:.3f})"
    shown = f"gte(t\\,{start})*(gte(t\\,{end})+lt(t\\,{end})*{phase})"
    src = _retimed_video(stamp_start, answer_speed)
    scored = (
        f"{src}"
        f"[src][1:v]overlay=x=0:y=0:enable='lt(t\\,{start})'[pre];"
        f"[pre][2:v]overlay=x=0:y=0:enable='{shown}'[scored];"
        f"[scored][3:v]overlay=x=0:y=0:enable='gte(t\\,{start})*lt(t\\,{end})*{phase}'[played];"
    )
    if end_card:
        graph = (
            f"{scored}"
            f"[played]tpad=stop_mode=clone:stop_duration={_END_CARD_S:.3f}[padded];"
            f"[padded]split[clean][toblur];"
            f"[toblur]gblur=sigma={style.blur_sigma:.0f}[blurred];"
            f"[clean][blurred]overlay=enable='gte(t\\,{cut})'[soft];"
            f"[soft][4:v]overlay=enable='gte(t\\,{cut})'[card];"
            f"[card][5:v]overlay=x=0:y=0[vout]"
        )
    else:
        graph = f"{scored}[played][4:v]overlay=x=0:y=0[vout]"
    end_dir = Path(tempfile.mkdtemp(prefix="endcard-"))
    end_card_path = end_dir / "endcard.png"
    footer = end_dir / "footer.png"
    if end_card:
        render_end_card(end_card_path, style)
    render_footer(footer, style)
    if _has_audio(video):
        graph += ";" + _retimed_audio(stamp_start, answer_speed, duration, pad, answer_pitch)
    command = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(video),
        "-loop",
        "1",
        "-t",
        f"{total:.3f}",
        "-i",
        str(frames.before),
        "-loop",
        "1",
        "-t",
        f"{total:.3f}",
        "-i",
        str(frames.after),
        "-loop",
        "1",
        "-t",
        f"{total:.3f}",
        "-i",
        str(frames.flash),
    ]
    if end_card:
        command += [
            "-loop",
            "1",
            "-t",
            f"{total:.3f}",
            "-i",
            str(end_card_path),
        ]
    command += [
        "-loop",
        "1",
        "-t",
        f"{total:.3f}",
        "-i",
        str(footer),
        "-filter_complex",
        graph,
        "-map",
        "[vout]",
    ]
    if _has_audio(video):
        command += ["-map", "[aout]", "-c:a", "aac", "-b:a", style.audio_bitrate]
    command += [
        "-c:v",
        "libx264",
        "-preset",
        style.preset,
        "-crf",
        str(style.crf),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(destination),
    ]
    try:
        completed = subprocess.run(command, capture_output=True, text=True)
    finally:
        end_card_path.unlink(missing_ok=True)
        footer.unlink(missing_ok=True)
        end_dir.rmdir()
    if completed.returncode != 0:
        tail = (completed.stderr or "").strip().splitlines()[-20:]
        raise RuntimeError("scoreboard ffmpeg failed:\n" + "\n".join(tail))


def detect_stamp_window(video: Path, style: ReelStyle | None = None) -> tuple[float, float]:
    """First and last moment the coloured stamp is on screen.

    Samples the upper band, where the stamp is burned and the lower-thirds
    graphics are not.
    """
    style = style or ReelStyle()
    with tempfile.TemporaryDirectory(prefix="stampscan-") as raw:
        work = Path(raw)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(video),
                "-vf",
                "fps=10,scale=270:480",
                str(work / "f%03d.png"),
            ],
            check=True,
        )
        hits: list[float] = []
        frames = sorted(work.glob("f*.png"))
        for index, path in enumerate(frames):
            if _stamp_pixels(path) > 400:
                hits.append(index / 10.0)
    if not hits:
        raise RuntimeError(f"no stamp found in {video.name}")
    return hits[0], hits[-1] + style.blink_on_s * 0.5


def _stamp_pixels(path: Path) -> int:
    from PIL import Image

    image = Image.open(path).convert("RGB")
    width, height = image.size
    crop = image.crop((width // 5, 0, 4 * width // 5, int(height * 0.32)))
    count = 0
    for red, green, blue in crop.getdata():
        if red > 190 and blue < 100 and red > green + 50:
            count += 1
    return count


def _paint(
    destination: Path,
    board: ScoreBoard,
    phase: str,
    width: int,
    font_file: Path | None,
    *,
    flash: bool,
) -> None:
    from PIL import Image, ImageDraw, ImageFont

    slots = board.slots or (
        ScoreSlot(board.left_name, board.left_speaker, board.left_before, board.left_after),
        ScoreSlot(board.right_name, board.right_speaker, board.right_before, board.right_after),
    )
    scores = [slot.before if phase == "before" else slot.after for slot in slots]
    wide = len(slots) > 2
    height = _STRIP_FOUR if wide else _STRIP_H
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    name_size = 28 if wide else 34
    score_size = 44 if wide else 52
    name_font = _font(ImageFont, font_file, name_size)
    score_font = _font(ImageFont, font_file, score_size)
    label_font = _font(ImageFont, font_file, 30)
    bar_bottom = height - 8 if wide else _BAR_BOTTOM
    if flash:
        bar_fill = _FLASH_YELLOW
        name_fill = (10, 10, 10, 255)
        stroke = _FLASH_YELLOW
        chip_text = (255, 255, 255, 255)
    else:
        bar_fill = (0, 0, 0, 214)
        name_fill = (255, 255, 255, 255)
        stroke = (0, 0, 0, 255)
        chip_text = (255, 255, 255, 255)
    draw.rounded_rectangle(
        (16, _BAR_TOP, width - 16, bar_bottom),
        radius=22,
        fill=bar_fill,
    )
    chip_y = 46 if wide else None
    _chip(draw, board.label, label_font, width, _rgba(board.accent, 255), chip_text, cy=chip_y)
    if wide:
        _paint_columns(
            draw,
            slots,
            scores,
            board,
            name_font,
            score_font,
            width,
            name_fill=name_fill,
            stroke_fill=stroke,
            flash=flash,
        )
    else:
        for index, score, anchor, align in (
            (0, scores[0], 40, "left"),
            (1, scores[1], width - 40, "right"),
        ):
            _side(
                draw,
                f"{slots[index].name}:",
                str(score),
                name_font,
                score_font,
                x=anchor,
                align=align,
                name_fill=name_fill,
                score_fill=_score_fill(board, index, score, flash=flash),
                stroke_fill=stroke,
            )
    canvas.save(destination)


def _paint_columns(
    draw,
    slots: tuple[ScoreSlot, ...],
    scores: list[int],
    board: ScoreBoard,
    name_font,
    score_font,
    width: int,
    *,
    name_fill: tuple[int, int, int, int],
    stroke_fill: tuple[int, int, int, int],
    flash: bool,
) -> None:
    inner_left, inner_right = 28, width - 28
    col_w = (inner_right - inner_left) / len(slots)
    cy = 112
    for index, slot in enumerate(slots):
        score = scores[index]
        cx = inner_left + col_w * (index + 0.5)
        _centered_pair(
            draw,
            f"{slot.name}:",
            str(score),
            name_font,
            score_font,
            cx=cx,
            cy=cy,
            name_fill=name_fill,
            score_fill=_score_fill(board, index, score, flash=flash),
            stroke_fill=stroke_fill,
        )


def _centered_pair(
    draw,
    name: str,
    score: str,
    name_font,
    score_font,
    *,
    cx: float,
    cy: float,
    name_fill: tuple[int, int, int, int],
    score_fill: tuple[int, int, int, int],
    stroke_fill: tuple[int, int, int, int],
) -> None:
    name_box = draw.textbbox((0, 0), name, font=name_font)
    score_box = draw.textbbox((0, 0), score, font=score_font, stroke_width=4)
    name_w = name_box[2] - name_box[0]
    score_w = score_box[2] - score_box[0]
    gap = 8
    total = name_w + gap + score_w
    origin = cx - total / 2
    name_h = name_box[3] - name_box[1]
    score_h = score_box[3] - score_box[1]
    draw.text(
        (origin, cy - name_h / 2 - name_box[1]),
        name,
        font=name_font,
        fill=name_fill,
    )
    draw.text(
        (origin + name_w + gap, cy - score_h / 2 - score_box[1]),
        score,
        font=score_font,
        fill=score_fill,
        stroke_width=4,
        stroke_fill=stroke_fill,
    )


def _score_is_hot(board: ScoreBoard, index: int, score: int) -> bool:
    before = board.slots[index].before if board.slots else (
        board.left_before if index == 0 else board.right_before
    )
    return index == board.scoring_index and score != before


def _score_fill(
    board: ScoreBoard, index: int, score: int, *, flash: bool
) -> tuple[int, int, int, int]:
    if _score_is_hot(board, index, score):
        if flash:
            return (10, 10, 10, 255)
        return (255, 230, 0, 255)
    if flash:
        return (10, 10, 10, 255)
    return (255, 255, 255, 255)


def _chip(
    draw,
    label: str,
    font,
    width: int,
    fill: tuple[int, int, int, int],
    text_fill: tuple[int, int, int, int],
    cy: float | None = None,
) -> None:
    box = draw.textbbox((0, 0), label, font=font)
    text_w = box[2] - box[0]
    text_h = box[3] - box[1]
    cx = width / 2
    if cy is None:
        cy = (_BAR_TOP + _BAR_BOTTOM) / 2
    pad_x, pad_y = 16, 10
    rect = (
        cx - text_w / 2 - pad_x,
        cy - text_h / 2 - pad_y,
        cx + text_w / 2 + pad_x,
        cy + text_h / 2 + pad_y,
    )
    draw.rounded_rectangle(rect, radius=14, fill=fill)
    draw.text(
        (cx - text_w / 2 - box[0], cy - text_h / 2 - box[1]),
        label,
        font=font,
        fill=text_fill,
    )


def _side(
    draw,
    name: str,
    score: str,
    name_font,
    score_font,
    *,
    x: float,
    align: str,
    name_fill: tuple[int, int, int, int],
    score_fill: tuple[int, int, int, int],
    stroke_fill: tuple[int, int, int, int],
) -> None:
    name_box = draw.textbbox((0, 0), name, font=name_font)
    score_box = draw.textbbox((0, 0), score, font=score_font, stroke_width=5)
    name_w = name_box[2] - name_box[0]
    score_w = score_box[2] - score_box[0]
    gap = 12
    total = name_w + gap + score_w
    origin = x if align == "left" else x - total
    cy = (_BAR_TOP + _BAR_BOTTOM) / 2
    name_h = name_box[3] - name_box[1]
    score_h = score_box[3] - score_box[1]
    name_y = cy - name_h / 2 - name_box[1]
    score_y = cy - score_h / 2 - score_box[1]
    draw.text(
        (origin, name_y),
        name,
        font=name_font,
        fill=name_fill,
    )
    draw.text(
        (origin + name_w + gap, score_y),
        score,
        font=score_font,
        fill=score_fill,
        stroke_width=5,
        stroke_fill=stroke_fill,
    )


def _panel_speakers(report: dict, highlight: Highlight) -> list[str]:
    """Scored guests only. The moderator is not on this metric, so the bar never shows them."""
    moderator = _moderator(report)
    rows = ((report.get("verdict") or {}).get("scoreboard")) or []
    names = [str(row.get("speaker") or "") for row in rows if row.get("speaker")]
    if len(names) < 2:
        blocks = (report.get("behavioral_analysis") or {}).get("speakers") or []
        names = [str(block.get("speaker") or "") for block in blocks if block.get("speaker")]
    kept: list[str] = []
    for name in names:
        if not name or name in {"Záznam", "Zaznam"}:
            continue
        if moderator and speaker_match(name, moderator):
            continue
        if any(speaker_match(name, seen) for seen in kept):
            continue
        kept.append(name)
    if len(kept) < 2:
        raise ValueError("report has fewer than two speakers")
    shown = kept[:4]
    if any(speaker_match(highlight.speaker, name) for name in shown):
        return shown
    if any(speaker_match(highlight.speaker, name) for name in kept):
        return [*shown[:3], highlight.speaker]
    raise KeyError(f"{highlight.speaker} is not a scored guest")


def _moderator(report: dict) -> str:
    for entry in (report.get("speaker_map") or {}).get("entries") or []:
        if entry.get("role") == "moderator" and entry.get("name"):
            return str(entry["name"])
    return ""


def _short_name(full: str) -> str:
    last = full.split()[-1]
    folded = unicodedata.normalize("NFKD", last)
    folded = "".join(ch for ch in folded if not unicodedata.combining(ch))
    return folded[:1].upper() + folded[1:]


def _font(image_font, font_file: Path | None, size: int):
    if font_file is not None:
        return image_font.truetype(str(font_file), size=size)
    return image_font.load_default()


def _rgba(hex_colour: str, alpha: int) -> tuple[int, int, int, int]:
    hex_colour = hex_colour.lstrip("#")
    return (int(hex_colour[0:2], 16), int(hex_colour[2:4], 16), int(hex_colour[4:6], 16), alpha)


def render_end_card(destination: Path, style: ReelStyle | None = None) -> Path:
    """Centered end-card line in the same face as the scoreboard and stamps."""
    from PIL import Image, ImageDraw, ImageFont

    style = style or ReelStyle()
    destination.parent.mkdir(parents=True, exist_ok=True)
    font_file = find_font_file()
    canvas = Image.new("RGBA", (style.width, style.height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    top_limit = 360
    bottom_limit = style.height - 180
    size = _END_CARD_SIZE
    font = _font(ImageFont, font_file, size)
    stroke = max(6, size // 10)
    max_width = style.width - 100
    rows = _end_lines(draw, font, max_width, stroke)
    gap = 22
    total_h = _block_height(draw, [text for text, _fill in rows], font, stroke, gap)
    while size > 72 and (
        total_h > bottom_limit - top_limit
        or _widest(draw, [text for text, _fill in rows], font, stroke) > max_width
    ):
        size -= 4
        font = _font(ImageFont, font_file, size)
        stroke = max(8, size // 8)
        rows = _end_lines(draw, font, max_width, stroke)
        total_h = _block_height(draw, [text for text, _fill in rows], font, stroke, gap)
    boxes = [draw.textbbox((0, 0), text, font=font, stroke_width=stroke) for text, _fill in rows]
    heights = [box[3] - box[1] for box in boxes]
    y = top_limit + max(0, (bottom_limit - top_limit - total_h) / 2)
    for (text, fill), box, height in zip(rows, boxes, heights):
        width = box[2] - box[0]
        x = (style.width - width) / 2 - box[0]
        draw.text(
            (x, y - box[1]),
            text,
            font=font,
            fill=fill,
            stroke_width=stroke,
            stroke_fill=(0, 0, 0, 255),
        )
        y += height + gap
    canvas.save(destination)
    return destination


def render_footer(destination: Path, style: ReelStyle | None = None) -> Path:
    """Small disclaimer along the bottom edge, on for the whole reel."""
    from PIL import Image, ImageDraw, ImageFont

    style = style or ReelStyle()
    destination.parent.mkdir(parents=True, exist_ok=True)
    font_file = find_font_file()
    canvas = Image.new("RGBA", (style.width, style.height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    font = _font(ImageFont, font_file, 36)
    stroke = 4
    box = draw.textbbox((0, 0), _FOOTER, font=font, stroke_width=stroke)
    text_w = box[2] - box[0]
    text_h = box[3] - box[1]
    cx = style.width / 2
    pad_x, pad_y = 28, 8
    bottom = style.height - 16
    rect = (
        cx - text_w / 2 - pad_x,
        bottom - text_h - pad_y * 2,
        cx + text_w / 2 + pad_x,
        bottom,
    )
    draw.rounded_rectangle(rect, radius=14, fill=(72, 72, 72, 168))
    draw.text(
        (cx - text_w / 2 - box[0], rect[1] + pad_y - box[1]),
        _FOOTER,
        font=font,
        fill=(255, 255, 255, 255),
        stroke_width=stroke,
        stroke_fill=(0, 0, 0, 255),
    )
    canvas.save(destination)
    return destination


def _end_lines(draw, font, max_width: int, stroke: int) -> list[tuple[str, tuple[int, int, int, int]]]:
    rows: list[tuple[str, tuple[int, int, int, int]]] = []
    for sentence, fill in _END_CARD_LINES:
        for line in _wrap_line(draw, sentence, font, max_width, stroke):
            rows.append((line, fill))
    return rows


def _block_height(draw, lines: list[str], font, stroke: int, gap: int) -> int:
    heights = [
        draw.textbbox((0, 0), line, font=font, stroke_width=stroke)[3]
        - draw.textbbox((0, 0), line, font=font, stroke_width=stroke)[1]
        for line in lines
    ]
    return sum(heights) + gap * (len(lines) - 1)


def _widest(draw, lines: list[str], font, stroke: int) -> int:
    return max(_line_width(draw, line, font, stroke) for line in lines)


def _wrap_line(draw, text: str, font, max_width: int, stroke: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        trial = word if not current else f"{current} {word}"
        if _line_width(draw, trial, font, stroke) <= max_width or not current:
            current = trial
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def _line_width(draw, line: str, font, stroke: int = 8) -> int:
    box = draw.textbbox((0, 0), line, font=font, stroke_width=stroke)
    return box[2] - box[0]


def _has_audio(video: Path) -> bool:
    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
            str(video),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return bool((completed.stdout or "").strip())


def _duration(video: Path) -> float:
    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=nw=1:nk=1",
            str(video),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(completed.stdout.strip())
